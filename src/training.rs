//! One training run: writes the run config, starts the worker, turns its
//! events into UI state and keeps a log on disk (`runs/<id>/`).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use chrono::Local;
use serde_json::json;

use crate::catalog::TaskKind;
use crate::dataset::{DataFormat, DataReport};
use crate::i18n::t;
use crate::project::{Project, RunRecord, RunStatus};
use crate::protocol::Event;
use crate::worker::{Launcher, WorkerMsg, WorkerProcess};

#[derive(Clone, Debug, Default)]
pub struct FailInfo {
    pub msg: String,
    pub code: Option<String>,
    pub hint: Option<String>,
    pub detail: Option<String>,
    pub package: Option<String>,
}

#[derive(Clone, Debug)]
pub enum Outcome {
    Done { metrics: BTreeMap<String, f64>, stopped: bool },
    Failed(FailInfo),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogKind {
    Info,
    Warn,
    Stage,
    Raw,
}

pub struct TrainRun {
    pub run_id: String,
    pub run_dir: PathBuf,
    pub output_dir: PathBuf,
    proc: WorkerProcess,
    pub started: Instant,
    pub stage: String,
    pub stage_msg: String,
    pub step: u64,
    pub total: u64,
    pub epoch: Option<f64>,
    pub loss: Option<f64>,
    pub eta: Option<f64>,
    pub download: Option<(String, u64, u64)>,
    /// (step, smoothed training loss)
    pub loss_points: Vec<[f64; 2]>,
    /// metric name → (step, value)
    pub metrics: BTreeMap<String, Vec<[f64; 2]>>,
    pub logs: Vec<(LogKind, String)>,
    pub samples: Vec<String>,
    pub outcome: Option<Outcome>,
    events_file: Option<std::io::BufWriter<std::fs::File>>,
    log_file: Option<std::io::BufWriter<std::fs::File>>,
    raw_tail: Vec<String>,
}

/// Loss and metric curves of a finished run, read back from its `events.jsonl`.
#[derive(Clone, Debug, Default)]
pub struct Curves {
    /// (step, training loss)
    pub loss: Vec<[f64; 2]>,
    /// metric name → (step, value)
    pub metrics: BTreeMap<String, Vec<[f64; 2]>>,
}

impl Curves {
    pub fn load(run_dir: &std::path::Path) -> Curves {
        let mut curves = Curves::default();
        let Ok(text) = std::fs::read_to_string(run_dir.join("events.jsonl")) else { return curves };
        let mut last_step = 0;
        for line in text.lines() {
            match serde_json::from_str::<Event>(line) {
                Ok(Event::Progress { step, loss, .. }) => {
                    last_step = step;
                    if let Some(l) = loss
                        && l.is_finite()
                        && curves.loss.last().map(|p| p[0] as u64) != Some(step)
                    {
                        curves.loss.push([step as f64, l]);
                    }
                }
                Ok(Event::Metric { name, value, step, .. }) => {
                    curves.metrics.entry(name).or_default().push([step.unwrap_or(last_step) as f64, value]);
                }
                _ => {}
            }
        }
        curves
    }
}

pub fn format_name(format: &DataFormat) -> &'static str {
    match format {
        DataFormat::Csv { .. } => "csv",
        DataFormat::Excel => "excel",
        DataFormat::JsonLines => "jsonl",
        DataFormat::Json => "json",
        DataFormat::PlainText => "text",
        DataFormat::TextFolder => "text_folder",
        DataFormat::ImageFolder => "image_folder",
    }
}

/// The JSON config understood by `python -m modelcraft_worker train` (see docs/PROTOCOL.md).
pub fn build_config(project: &Project, report: &DataReport, run_dir: &std::path::Path) -> serde_json::Value {
    let task = project.task.unwrap_or(TaskKind::Tabular);
    let mut data = serde_json::to_value(&project.data).unwrap_or_else(|_| json!({}));
    data["format"] = json!(format_name(&report.format));
    data["delimiter"] = match report.format {
        DataFormat::Csv { delimiter } => json!((delimiter as char).to_string()),
        _ => serde_json::Value::Null,
    };
    data["encoding"] = json!(report.encoding);
    data["chat_layout"] = match report.chat_layout {
        Some(l) => json!(l.api_name()),
        None => serde_json::Value::Null,
    };
    json!({
        "task": task.api_name(),
        "model_id": project.model_id,
        "output_dir": run_dir.join("model"),
        "run_dir": run_dir,
        "stop_file": run_dir.join("STOP"),
        "data": data,
        "train": project.train,
    })
}

impl TrainRun {
    pub fn start(
        launcher: &Launcher,
        project: &mut Project,
        report: &DataReport,
        ctx: &egui::Context,
    ) -> anyhow::Result<TrainRun> {
        let run_id = Local::now().format("%Y%m%d-%H%M%S").to_string();
        let run_dir = project.runs_dir().join(&run_id);
        std::fs::create_dir_all(&run_dir)?;
        let config = build_config(project, report, &run_dir);
        let config_path = run_dir.join("config.json");
        std::fs::write(&config_path, serde_json::to_string_pretty(&config)?)?;
        let config_arg = config_path.to_string_lossy().to_string();
        let proc = WorkerProcess::spawn(
            launcher,
            &["train", "--config", &config_arg],
            Some(run_dir.join("STOP")),
            Some(ctx.clone()),
        )?;
        let output_dir = run_dir.join("model");
        project.runs.push(RunRecord {
            id: run_id.clone(),
            started: Local::now(),
            duration_s: 0.0,
            status: RunStatus::Running,
            model_id: project.model_id.clone(),
            output_dir: output_dir.clone(),
            metrics: BTreeMap::new(),
            error: None,
            preset: Some(project.train.preset),
        });
        project.touch_and_save();
        Ok(TrainRun {
            events_file: std::fs::File::create(run_dir.join("events.jsonl")).ok().map(std::io::BufWriter::new),
            log_file: std::fs::File::create(run_dir.join("train.log")).ok().map(std::io::BufWriter::new),
            run_id,
            run_dir,
            output_dir,
            proc,
            started: Instant::now(),
            stage: "start".into(),
            stage_msg: t("Запуск Python…", "Starting Python…").into(),
            step: 0,
            total: 0,
            epoch: None,
            loss: None,
            eta: None,
            download: None,
            loss_points: Vec::new(),
            metrics: BTreeMap::new(),
            logs: Vec::new(),
            samples: Vec::new(),
            outcome: None,
            raw_tail: Vec::new(),
        })
    }

    pub fn is_running(&self) -> bool {
        self.proc.is_running()
    }

    pub fn stop_requested(&self) -> bool {
        self.proc.stop_requested()
    }

    pub fn request_stop(&mut self) {
        self.proc.request_stop();
        self.push_log(LogKind::Stage, t("Остановка: сохраняем модель…", "Stopping: saving the model…").into());
    }

    pub fn kill(&mut self) {
        self.proc.kill();
    }

    pub fn fraction(&self) -> f32 {
        if self.total == 0 { 0.0 } else { self.step as f32 / self.total as f32 }
    }

    fn push_log(&mut self, kind: LogKind, msg: String) {
        if let Some(f) = &mut self.log_file {
            let _ = writeln!(f, "{msg}");
        }
        self.logs.push((kind, msg));
        if self.logs.len() > 3000 {
            self.logs.drain(..1000);
        }
    }

    /// Processes worker output. Returns `true` when the run has just finished.
    pub fn poll(&mut self) -> bool {
        let mut finished = false;
        let msgs = self.proc.poll();
        let wrote = !msgs.is_empty();
        for msg in msgs {
            match msg {
                WorkerMsg::Event(event) => {
                    if let Some(f) = &mut self.events_file
                        && let Ok(line) = serde_json::to_string(&event)
                    {
                        let _ = writeln!(f, "{line}");
                    }
                    self.on_event(event);
                }
                WorkerMsg::Line(line) => {
                    self.raw_tail.push(line.clone());
                    if self.raw_tail.len() > 40 {
                        self.raw_tail.remove(0);
                    }
                    self.push_log(LogKind::Raw, line);
                }
                WorkerMsg::Exited(code) => {
                    finished = true;
                    if self.outcome.is_none() {
                        let stopped = self.proc.stop_requested();
                        self.outcome = Some(if stopped && self.output_dir.join("modelcraft.json").exists() {
                            Outcome::Done { metrics: BTreeMap::new(), stopped: true }
                        } else if stopped {
                            Outcome::Failed(FailInfo {
                                msg: t(
                                    "Обучение прервано до сохранения модели.",
                                    "Training was stopped before a model was saved.",
                                )
                                .into(),
                                code: Some("stopped".into()),
                                ..Default::default()
                            })
                        } else {
                            Outcome::Failed(FailInfo {
                                msg: t("Python-процесс неожиданно завершился.", "The Python process exited unexpectedly.").into(),
                                code: Some(if code.is_none() { "killed".into() } else { "crash".into() }),
                                hint: Some(
                                    t(
                                        "Часто это нехватка оперативной памяти. Попробуйте модель поменьше или режим «Быстрая проверка».",
                                        "This is often a lack of RAM. Try a smaller model or the “Quick test” preset.",
                                    )
                                    .into(),
                                ),
                                detail: Some(format!("exit code: {code:?}\n{}", self.raw_tail.join("\n"))),
                                package: None,
                            })
                        });
                    }
                }
            }
        }
        // Flush every batch: if the app is closed or crashes, the log on disk is complete.
        if wrote {
            if let Some(f) = &mut self.events_file {
                let _ = f.flush();
            }
            if let Some(f) = &mut self.log_file {
                let _ = f.flush();
            }
        }
        finished
    }

    fn on_event(&mut self, event: Event) {
        match event {
            Event::Log { level, msg } => {
                if level == "sample" {
                    self.samples.push(msg.clone());
                }
                let kind = if level == "warn" || level == "warning" { LogKind::Warn } else { LogKind::Info };
                self.push_log(kind, msg);
            }
            Event::Stage { stage, msg } => {
                self.stage = stage;
                self.stage_msg = msg.clone();
                if self.stage != "download" {
                    self.download = None;
                }
                self.push_log(LogKind::Stage, msg);
            }
            Event::Download { file, done, total } => self.download = Some((file, done, total)),
            Event::Progress { step, total, epoch, loss, eta_s, .. } => {
                self.step = step;
                self.total = total;
                self.epoch = epoch;
                self.eta = eta_s;
                if let Some(l) = loss
                    && l.is_finite()
                {
                    self.loss = Some(l);
                    if self.loss_points.last().map(|p| p[0] as u64) != Some(step) {
                        self.loss_points.push([step as f64, l]);
                    }
                }
            }
            Event::Metric { name, value, step, .. } => {
                let x = step.unwrap_or(self.step) as f64;
                self.metrics.entry(name).or_default().push([x, value]);
            }
            Event::Done { metrics, stopped, .. } => {
                self.outcome = Some(Outcome::Done { metrics, stopped });
            }
            Event::Error { msg, code, hint, detail, package, .. } => {
                self.push_log(LogKind::Warn, format!("✖ {msg}"));
                self.outcome = Some(Outcome::Failed(FailInfo { msg, code, hint, detail, package }));
            }
            _ => {}
        }
    }

    /// Latest value of a validation metric.
    pub fn last_metric(&self, name: &str) -> Option<f64> {
        self.metrics.get(name).and_then(|v| v.last()).map(|p| p[1])
    }

    /// A plain-language interpretation of the curves so far.
    pub fn interpretation(&self) -> Option<(crate::dataset::Level, String)> {
        use crate::dataset::Level;
        let val = self.metrics.get("val_loss");
        if let Some(v) = val
            && v.len() >= 3
        {
            let best = v.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            let last = v.last().map(|p| p[1]).unwrap_or(best);
            if last > best * 1.15 {
                return Some((
                    Level::Warn,
                    t(
                        "Ошибка на проверочных данных начала расти — модель «зубрит» примеры (переобучение). В следующий раз попробуйте меньше эпох или добавьте примеров.",
                        "Validation loss started to grow — the model is memorising examples (overfitting). Next time try fewer epochs or add more examples.",
                    )
                    .into(),
                ));
            }
            // Training loss far below validation loss: the gap means memorising, not learning.
            let n = self.loss_points.len();
            if n >= 6 {
                let train_last = self.loss_points[n - n / 3..].iter().map(|p| p[1]).sum::<f64>() / (n / 3) as f64;
                if train_last < last * 0.6 {
                    return Some((
                        Level::Info,
                        t(
                            "Модель хорошо выучила обучающие примеры, но на новых ошибается заметно чаще — она начинает их заучивать. Больше разнообразных примеров дадут лучший результат.",
                            "The model has learned the training examples well but makes clearly more mistakes on new ones — it is starting to memorise. More varied examples will give a better result.",
                        )
                        .into(),
                    ));
                }
            }
        }
        if self.loss_points.len() >= 6 {
            let n = self.loss_points.len();
            let first: f64 = self.loss_points[..n / 3].iter().map(|p| p[1]).sum::<f64>() / (n / 3) as f64;
            let last: f64 = self.loss_points[n - n / 3..].iter().map(|p| p[1]).sum::<f64>() / (n / 3) as f64;
            if last < first * 0.97 {
                return Some((
                    Level::Ok,
                    t("Ошибка уменьшается — модель учится ✔", "The loss is going down — the model is learning ✔")
                        .into(),
                ));
            } else if last > first * 1.1 {
                return Some((
                    Level::Warn,
                    t(
                        "Ошибка растёт. Если так продолжится — уменьшите скорость обучения в расширенных настройках.",
                        "The loss is growing. If it continues, lower the learning rate in advanced settings.",
                    )
                    .into(),
                ));
            } else {
                return Some((
                    Level::Info,
                    t(
                        "Ошибка почти не меняется — модель уточняет детали.",
                        "The loss is flat — the model is polishing details.",
                    )
                    .into(),
                ));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves_are_read_back_from_events() {
        let dir = std::env::temp_dir().join(format!("modelcraft-curves-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let events = [
            r#"{"type":"stage","stage":"train","msg":"…"}"#,
            r#"{"type":"progress","step":1,"total":3,"loss":2.5}"#,
            r#"{"type":"progress","step":2,"total":3,"loss":2.0}"#,
            r#"{"type":"metric","name":"val_loss","value":1.9}"#,
            "not json",
            r#"{"type":"progress","step":3,"total":3,"loss":1.5}"#,
            r#"{"type":"metric","name":"val_loss","value":1.7,"step":3}"#,
        ];
        std::fs::write(dir.join("events.jsonl"), events.join("\n")).unwrap();
        let curves = Curves::load(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(curves.loss, vec![[1.0, 2.5], [2.0, 2.0], [3.0, 1.5]]);
        assert_eq!(curves.metrics["val_loss"], vec![[2.0, 1.9], [3.0, 1.7]]);
        assert!(Curves::load(std::path::Path::new("/nonexistent/run")).loss.is_empty());
    }
}
