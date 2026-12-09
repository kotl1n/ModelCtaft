//! Lab lessons: a guided project where theory sits next to the real wizard.
//!
//! A lesson is an ordinary project with a [`LessonProgress`] attached. Each section
//! belongs to one wizard step and has a bit of theory, practice tasks that check
//! themselves against the project state, and a short quiz. The content lives in
//! `assets/lessons.json` (Russian + English), so it can be edited without Rust.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::catalog::TaskKind;
use crate::dataset::Level;
use crate::i18n::L;
use crate::project::{Preset, RunStatus, Step};
use crate::session::ProjectSession;

#[derive(Clone, Debug, Deserialize)]
pub struct Lesson {
    pub id: String,
    pub task: TaskKind,
    /// Catalog id of the model the lesson is written for.
    pub model: String,
    pub minutes: u32,
    pub title: L,
    pub summary: L,
    #[serde(default)]
    pub skills: Vec<L>,
    pub sections: Vec<Section>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Section {
    /// The wizard step this section is about.
    pub step: Step,
    pub title: L,
    #[serde(default)]
    pub theory: Vec<Block>,
    #[serde(default)]
    pub tasks: Vec<Task>,
    #[serde(default)]
    pub quiz: Option<Quiz>,
}

/// A piece of theory. Texts may use `**bold**`.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Block {
    P { text: L },
    Term { term: L, text: L },
    Tip { text: L },
    Formula { formula: String, text: L },
}

#[derive(Clone, Debug, Deserialize)]
pub struct Task {
    pub text: L,
    pub check: Check,
}

/// How a practice task checks itself.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Check {
    StepReached {
        step: Step,
    },
    ModelIs {
        model: String,
    },
    /// Data is loaded and has no blocking problems.
    DataReady,
    /// The target column is one of these (the example data has Russian and English names).
    TargetIs {
        columns: Vec<String>,
    },
    PresetIs {
        preset: Preset,
    },
    RunDone,
    RunWithPreset {
        preset: Preset,
    },
    MetricAtLeast {
        name: String,
        value: f64,
    },
    /// The sandbox answered at least once.
    SandboxUsed,
    /// A chat answer was compared with the original model.
    CompareUsed,
    Exported,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Quiz {
    pub question: L,
    pub options: Vec<L>,
    pub answer: usize,
    pub explain: L,
}

#[derive(Deserialize)]
struct LessonsFile {
    lessons: Vec<Lesson>,
}

/// All built-in lessons, in order.
pub fn all() -> &'static [Lesson] {
    static LESSONS: OnceLock<Vec<Lesson>> = OnceLock::new();
    LESSONS.get_or_init(|| parse(include_str!("../assets/lessons.json")).unwrap_or_default())
}

fn parse(json: &str) -> anyhow::Result<Vec<Lesson>> {
    Ok(serde_json::from_str::<LessonsFile>(json)?.lessons)
}

pub fn find(id: &str) -> Option<&'static Lesson> {
    all().iter().find(|l| l.id == id)
}

/// 1-based number of a lesson in the course.
pub fn number(id: &str) -> usize {
    all().iter().position(|l| l.id == id).map(|i| i + 1).unwrap_or(0)
}

impl Lesson {
    pub fn task_count(&self) -> usize {
        self.sections.iter().map(|s| s.tasks.len()).sum()
    }

    pub fn quiz_count(&self) -> usize {
        self.sections.iter().filter(|s| s.quiz.is_some()).count()
    }
}

/// Progress through a lesson, stored in the lesson's `project.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LessonProgress {
    pub id: String,
    /// Section shown in the lab panel; `sections.len()` is the final summary page.
    pub section: usize,
    /// Done practice tasks as "section.task" (once done, a task stays done).
    pub done: BTreeSet<String>,
    /// Quiz answers: section → chosen option.
    pub answers: BTreeMap<usize, usize>,
}

impl LessonProgress {
    pub fn new(id: &str) -> Self {
        LessonProgress { id: id.to_string(), ..Default::default() }
    }

    pub fn key(section: usize, task: usize) -> String {
        format!("{section}.{task}")
    }

    pub fn is_done(&self, section: usize, task: usize) -> bool {
        self.done.contains(&Self::key(section, task))
    }

    pub fn correct_answers(&self, lesson: &Lesson) -> usize {
        lesson
            .sections
            .iter()
            .enumerate()
            .filter(|(i, s)| s.quiz.as_ref().is_some_and(|q| self.answers.get(i) == Some(&q.answer)))
            .count()
    }

    /// The section's question is answered correctly (or the section has none).
    pub fn quiz_ok(&self, lesson: &Lesson, section: usize) -> bool {
        lesson
            .sections
            .get(section)
            .and_then(|s| s.quiz.as_ref())
            .is_none_or(|q| self.answers.get(&section) == Some(&q.answer))
    }

    pub fn section_complete(&self, lesson: &Lesson, section: usize) -> bool {
        let Some(s) = lesson.sections.get(section) else { return false };
        (0..s.tasks.len()).all(|t| self.is_done(section, t)) && self.quiz_ok(lesson, section)
    }

    /// Tasks done plus questions answered correctly.
    pub fn done_count(&self, lesson: &Lesson) -> usize {
        self.done.len() + self.correct_answers(lesson)
    }

    /// Share of tasks and questions done, 0..1.
    pub fn fraction(&self, lesson: &Lesson) -> f32 {
        let total = lesson.task_count() + lesson.quiz_count();
        if total == 0 {
            return 0.0;
        }
        self.done_count(lesson) as f32 / total as f32
    }

    pub fn finished(&self, lesson: &Lesson) -> bool {
        (0..lesson.sections.len()).all(|i| self.section_complete(lesson, i))
    }
}

/// Is a practice task fulfilled by the current state of the project?
pub fn passes(check: &Check, s: &ProjectSession) -> bool {
    let done_runs = || s.project.runs.iter().filter(|r| r.status == RunStatus::Done);
    match check {
        Check::StepReached { step } => s.step >= *step,
        Check::ModelIs { model } => s.project.model_id == *model,
        Check::DataReady => s.report.is_some() && !s.issues.iter().any(|i| i.level == Level::Error),
        Check::TargetIs { columns } => columns.contains(&s.project.data.target_col),
        Check::PresetIs { preset } => s.project.train.preset == *preset,
        Check::RunDone => done_runs().next().is_some(),
        Check::RunWithPreset { preset } => done_runs().any(|r| r.preset == Some(*preset)),
        Check::MetricAtLeast { name, value } => {
            done_runs().any(|r| r.metrics.get(name).is_some_and(|v| v.is_finite() && *v >= *value))
        }
        Check::SandboxUsed => s.serve.as_ref().is_some_and(|sv| {
            sv.result.is_some() || sv.chat.iter().any(|m| m.role == "assistant" && !m.content.trim().is_empty())
        }),
        Check::CompareUsed => s
            .serve
            .as_ref()
            .is_some_and(|sv| sv.chat.iter().any(|m| m.base_content.as_ref().is_some_and(|b| !b.trim().is_empty()))),
        Check::Exported => s.export.as_ref().is_some_and(|e| matches!(e.result, Some(Ok(_)))),
    }
}

/// Marks newly fulfilled tasks as done. Returns true if anything changed.
pub fn update(s: &mut ProjectSession) -> bool {
    let Some(progress) = &s.project.lesson else { return false };
    let Some(lesson) = find(&progress.id) else { return false };
    let mut newly = Vec::new();
    for (si, section) in lesson.sections.iter().enumerate() {
        for (ti, task) in section.tasks.iter().enumerate() {
            if !progress.is_done(si, ti) && passes(&task.check, s) {
                newly.push(LessonProgress::key(si, ti));
            }
        }
    }
    if newly.is_empty() {
        return false;
    }
    if let Some(progress) = &mut s.project.lesson {
        progress.done.extend(newly);
    }
    s.project.touch_and_save();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_lessons_parse_and_are_consistent() {
        let lessons = parse(include_str!("../assets/lessons.json")).expect("lessons.json must parse");
        assert_eq!(lessons.len(), all().len());
        assert!(lessons.len() >= 4);
        let catalog = crate::catalog::Catalog::builtin();
        for lesson in &lessons {
            assert!(!lesson.sections.is_empty(), "{}", lesson.id);
            assert!(catalog.find(&lesson.model).is_some(), "{}: unknown model {}", lesson.id, lesson.model);
            let mut last = Step::Task;
            for (i, s) in lesson.sections.iter().enumerate() {
                assert!(s.step >= last, "{} section {i}: steps must not go back", lesson.id);
                last = s.step;
                for text in [&s.title.ru, &s.title.en] {
                    assert!(!text.trim().is_empty(), "{} section {i}: empty title", lesson.id);
                }
                if let Some(q) = &s.quiz {
                    assert!(q.answer < q.options.len(), "{} section {i}: answer out of range", lesson.id);
                }
                for t in &s.tasks {
                    match &t.check {
                        Check::ModelIs { model } => assert_eq!(model, &lesson.model, "{} section {i}", lesson.id),
                        // Names of the final metrics a run stores (see RunRecord::metrics).
                        Check::MetricAtLeast { name, .. } => assert!(
                            ["accuracy", "f1", "r2", "mae", "perplexity"].contains(&name.as_str()),
                            "{} section {i}: unknown metric {name}",
                            lesson.id
                        ),
                        _ => {}
                    }
                }
            }
        }
    }

    #[test]
    fn progress_counts_tasks_and_quizzes() {
        let lesson = &all()[0];
        let mut p = LessonProgress::new(&lesson.id);
        assert_eq!(p.fraction(lesson), 0.0);
        assert!(!p.finished(lesson));
        for (si, s) in lesson.sections.iter().enumerate() {
            for ti in 0..s.tasks.len() {
                p.done.insert(LessonProgress::key(si, ti));
            }
            if let Some(q) = &s.quiz {
                p.answers.insert(si, q.answer);
            }
        }
        assert!(p.finished(lesson));
        assert_eq!(p.fraction(lesson), 1.0);
        assert_eq!(p.correct_answers(lesson), lesson.quiz_count());

        // A wrong answer does not count: the learner has to try again.
        let (si, q) = lesson.sections.iter().enumerate().find_map(|(i, s)| s.quiz.as_ref().map(|q| (i, q))).unwrap();
        p.answers.insert(si, (q.answer + 1) % q.options.len());
        assert!(!p.finished(lesson));
        assert!(!p.section_complete(lesson, si));
        assert!(p.fraction(lesson) < 1.0);
    }
}
