//! An open project: the saved [`Project`] plus everything transient
//! (data inspection, a running training, the playground, exports).

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};

use crate::app::{Shared, ToastKind, first_line};
use crate::catalog::TaskKind;
use crate::dataset::{self, DataReport, Issue};
use crate::i18n::t;
use crate::playground::ServeSession;
use crate::presets;
use crate::project::{Preset, Project, RunStatus, Step};
use crate::protocol::Event;
use crate::tf;
use crate::training::{FailInfo, Outcome, TrainRun};
use crate::worker::{WorkerMsg, WorkerProcess};

/// UI-only state of the project screen (inputs, toggles).
pub struct SessionUi {
    pub show_advanced: bool,
    pub custom_model: String,
    pub chat_input: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub compare: bool,
    pub text_input: String,
    pub image_path: String,
    pub form: std::collections::BTreeMap<String, String>,
    /// Cached `modelcraft.json` of the selected model.
    pub meta: Option<(PathBuf, serde_json::Value)>,
    /// The step whose page was drawn last frame (a new step starts scrolled to the top).
    pub shown_step: Option<Step>,
    /// Past run whose curves are shown on the training step (None = the latest one).
    pub chart_run: Option<String>,
    /// Curves of a past run, cached by run id.
    pub curves: Option<(String, crate::training::Curves)>,
    /// "Download from Hugging Face" panel on the data step.
    pub hf_open: bool,
    pub hf_repo: String,
    pub hf_config: String,
    pub hf_split: String,
    pub hf_max_rows: u32,
    /// Lab panel of a lesson project is hidden.
    pub lesson_hidden: bool,
    /// Wizard step the lab panel last reacted to.
    pub lesson_seen_step: Option<Step>,
    /// "Start the next lesson" was clicked (handled by the wizard, which owns the app).
    pub start_lesson: Option<String>,
}

impl Default for SessionUi {
    fn default() -> Self {
        Self {
            show_advanced: false,
            custom_model: String::new(),
            chat_input: String::new(),
            temperature: 0.7,
            max_tokens: 256,
            compare: false,
            text_input: String::new(),
            image_path: String::new(),
            form: Default::default(),
            meta: None,
            shown_step: None,
            chart_run: None,
            curves: None,
            hf_open: false,
            hf_repo: String::new(),
            hf_config: String::new(),
            hf_split: String::new(),
            hf_max_rows: 0,
            lesson_hidden: false,
            lesson_seen_step: None,
            start_lesson: None,
        }
    }
}

/// A short background job that ends with a path: an export, a zip archive or a dataset download.
pub struct WorkerJob {
    pub label: String,
    proc: Option<WorkerProcess>,
    zip_rx: Option<Receiver<Result<PathBuf, String>>>,
    pub status: String,
    /// Download progress 0..1, when the worker reports one.
    pub progress: Option<f32>,
    pub result: Option<Result<PathBuf, FailInfo>>,
}

impl WorkerJob {
    pub fn is_running(&self) -> bool {
        self.result.is_none()
    }

    pub fn cancel(&mut self) {
        if let Some(proc) = &mut self.proc {
            proc.kill();
        }
        self.result = Some(Err(FailInfo {
            msg: t("Отменено.", "Cancelled.").into(),
            code: Some("cancelled".into()),
            ..Default::default()
        }));
    }

    fn poll(&mut self) {
        if let Some(rx) = &self.zip_rx
            && let Ok(r) = rx.try_recv()
        {
            self.result = Some(r.map_err(|e| FailInfo { msg: e, ..Default::default() }));
        }
        if let Some(proc) = &mut self.proc {
            for msg in proc.poll() {
                match msg {
                    WorkerMsg::Event(Event::Stage { msg, .. }) => {
                        self.status = msg;
                        self.progress = None;
                    }
                    WorkerMsg::Event(Event::Download { done, total, .. }) if total > 0 => {
                        self.progress = Some((done as f64 / total as f64).clamp(0.0, 1.0) as f32);
                    }
                    WorkerMsg::Event(Event::Done { output_dir, .. }) => {
                        self.result = Some(Ok(PathBuf::from(output_dir)))
                    }
                    WorkerMsg::Event(Event::Error { msg, code, hint, detail, package, .. }) => {
                        self.result = Some(Err(FailInfo { msg, code, hint, detail, package }))
                    }
                    WorkerMsg::Exited(_) if self.result.is_none() => {
                        self.result = Some(Err(FailInfo {
                            msg: t("Экспорт завершился с ошибкой.", "Export failed.").into(),
                            ..Default::default()
                        }))
                    }
                    _ => {}
                }
            }
        }
    }
}

pub struct ProjectSession {
    pub project: Project,
    pub step: Step,
    pub report: Option<DataReport>,
    report_rx: Option<Receiver<Result<DataReport, String>>>,
    pub report_error: Option<String>,
    pub issues: Vec<Issue>,
    pub run: Option<TrainRun>,
    pub serve: Option<ServeSession>,
    pub export: Option<WorkerJob>,
    /// Download of a Hugging Face dataset (data step).
    pub fetch: Option<WorkerJob>,
    pub selected_run: Option<String>,
    pub ui: SessionUi,
    /// The step to return to once the (asynchronous) data check has finished.
    resume_step: Option<Step>,
}

impl ProjectSession {
    pub fn new(project: Project, shared: &Shared) -> Self {
        let mut s = ProjectSession {
            step: project.step,
            selected_run: project.latest_model_run().map(|r| r.id.clone()),
            project,
            report: None,
            report_rx: None,
            report_error: None,
            issues: Vec::new(),
            run: None,
            serve: None,
            export: None,
            fetch: None,
            ui: SessionUi::default(),
            resume_step: None,
        };
        if s.project.custom_model {
            s.ui.custom_model = s.project.model_id.clone();
        }
        if !s.project.data.path.is_empty() {
            s.inspect_data(shared);
        }
        // Data is checked in the background: come back to the saved step afterwards.
        if s.step > Step::Data && s.inspecting() {
            s.resume_step = Some(s.step);
        }
        // Never reopen on a step that is not reachable (any more).
        while s.step > Step::Task && !s.can_open(s.step) {
            s.step = Step::from_index(s.step.index() - 1);
        }
        s
    }

    pub fn task(&self) -> TaskKind {
        self.project.task.unwrap_or(TaskKind::Tabular)
    }

    pub fn is_training(&self) -> bool {
        self.run.as_ref().map(|r| r.is_running()).unwrap_or(false)
    }

    pub fn is_busy(&self) -> bool {
        self.is_training()
            || self.report_rx.is_some()
            || self.export.as_ref().map(|e| e.is_running()).unwrap_or(false)
            || self.serve.as_ref().map(|s| s.is_alive() && (!s.is_ready() || s.is_busy())).unwrap_or(false)
    }

    pub fn inspecting(&self) -> bool {
        self.report_rx.is_some()
    }

    // ------------------------------------------------------------------ navigation

    pub fn step_ok(&self, step: Step) -> bool {
        match step {
            Step::Task => self.project.task.is_some(),
            Step::Model => !self.project.model_id.trim().is_empty(),
            Step::Data => self.report.is_some() && !dataset::has_errors(&self.issues) && !self.inspecting(),
            Step::Settings => true,
            Step::Train => self.project.latest_model_run().is_some(),
            Step::Test => true,
        }
    }

    /// Why "Next" is disabled on a step.
    pub fn block_reason(&self, step: Step) -> Option<&'static str> {
        if self.step_ok(step) {
            return None;
        }
        Some(match step {
            Step::Task => t("Выберите задачу", "Choose a task"),
            Step::Model => t("Выберите модель", "Choose a model"),
            Step::Data if self.report.is_none() => t("Выберите данные для обучения", "Choose training data"),
            Step::Data => t("Исправьте ошибки в данных", "Fix the data problems"),
            Step::Train => t("Сначала обучите модель", "Train the model first"),
            _ => "",
        })
    }

    pub fn can_open(&self, step: Step) -> bool {
        Step::ALL.iter().take_while(|s| **s != step).all(|s| self.step_ok(*s))
    }

    pub fn go(&mut self, step: Step) {
        if self.can_open(step) && !(self.is_training() && step < Step::Train) {
            self.step = step;
            self.project.step = step;
            self.project.touch_and_save();
        }
    }

    // ------------------------------------------------------------------ choices

    pub fn set_task(&mut self, task: TaskKind, shared: &Shared) {
        if self.project.task == Some(task) {
            return;
        }
        self.project.task = Some(task);
        self.project.custom_model = false;
        self.project.model_id =
            shared.catalog.suggest(task, shared.hardware.as_ref()).map(|m| m.id.clone()).unwrap_or_default();
        let path = std::mem::take(&mut self.project.data.path);
        self.project.data = Default::default();
        // The same file can be reused only by tasks that read the same kind of input.
        let path_is_dir = Path::new(&path).is_dir();
        if !path.is_empty() && (path_is_dir == (task == TaskKind::ImageClassification) || task == TaskKind::Chat) {
            self.project.data.path = path;
        }
        self.report = None;
        self.issues.clear();
        self.apply_preset(self.project.train.preset, shared, true);
        self.project.touch_and_save();
        if !self.project.data.path.is_empty() {
            self.inspect_data(shared);
        }
    }

    pub fn set_model(&mut self, id: &str, custom: bool, shared: &Shared) {
        self.project.model_id = id.trim().to_string();
        self.project.custom_model = custom;
        if !self.project.train.customized {
            self.apply_preset(self.project.train.preset, shared, true);
        }
        self.project.touch_and_save();
    }

    pub fn apply_preset(&mut self, preset: Preset, shared: &Shared, keep_device: bool) {
        let device = self.project.train.device;
        let model = shared.catalog.find(&self.project.model_id);
        self.project.train = presets::config_for(self.task(), preset, model, shared.hardware.as_ref());
        if keep_device {
            self.project.train.device = device;
        }
        self.project.touch_and_save();
    }

    // ------------------------------------------------------------------ data

    pub fn set_data_path(&mut self, path: PathBuf, shared: &Shared) {
        self.project.data.path = path.to_string_lossy().to_string();
        // Columns of the previous file are meaningless for the new one.
        let keep = (self.project.data.val_split, self.project.data.system_prompt.clone());
        self.project.data = crate::project::DataConfig {
            path: self.project.data.path.clone(),
            val_split: keep.0,
            system_prompt: keep.1,
            ..Default::default()
        };
        self.project.touch_and_save();
        self.inspect_data(shared);
    }

    pub fn inspect_data(&mut self, shared: &Shared) {
        let path = PathBuf::from(self.project.data.path.trim());
        let (task, sheet) = (self.task(), self.project.data.sheet.clone());
        let (tx, rx) = channel();
        let ctx = shared.ctx.clone();
        std::thread::spawn(move || {
            let r = dataset::inspect(&path, task, &sheet).map_err(|e| e.to_string());
            let _ = tx.send(r);
            ctx.request_repaint();
        });
        self.report_rx = Some(rx);
        self.report_error = None;
    }

    pub fn revalidate(&mut self) {
        if let Some(report) = &self.report {
            self.issues = dataset::validate(report, self.task(), &self.project.data);
        }
    }

    pub fn use_demo(&mut self, shared: &mut Shared) {
        match crate::demo::create(self.task(), &self.project.data_dir()) {
            Ok(path) => {
                self.set_data_path(path, shared);
                shared.toast(ToastKind::Ok, t("Пример данных создан ✨", "Example data created ✨"));
            }
            Err(e) => shared.toast(ToastKind::Error, e.to_string()),
        }
    }

    pub fn on_dropped(&mut self, path: PathBuf, shared: &mut Shared) {
        if self.is_training() {
            return;
        }
        if self.step == Step::Test && self.task() == TaskKind::ImageClassification {
            self.ui.image_path = path.to_string_lossy().to_string();
            return;
        }
        if self.project.task.is_some() && self.step <= Step::Data {
            self.set_data_path(path, shared);
            if self.can_open(Step::Data) {
                self.step = Step::Data;
            }
        }
    }

    // ------------------------------------------------------------------ training

    pub fn start_training(&mut self, shared: &mut Shared) {
        if self.report.is_none() {
            return;
        }
        self.stop_playground();
        let Some(report) = &self.report else { return };
        match TrainRun::start(&shared.launcher(), &mut self.project, report, &shared.ctx) {
            Ok(run) => self.run = Some(run),
            Err(e) => shared.toast(
                ToastKind::Error,
                format!("{}: {e}", t("Не удалось запустить Python", "Could not start Python")),
            ),
        }
    }

    fn on_run_finished(&mut self, shared: &mut Shared) {
        let Some(run) = &self.run else { return };
        let (mut status, metrics, mut error) = match &run.outcome {
            Some(Outcome::Done { metrics, stopped, .. }) => {
                (if *stopped { RunStatus::Stopped } else { RunStatus::Done }, metrics.clone(), None)
            }
            Some(Outcome::Failed(f)) => (RunStatus::Failed, Default::default(), Some(f.msg.clone())),
            None => (RunStatus::Failed, Default::default(), None),
        };
        let duration = run.started.elapsed().as_secs_f64();
        let id = run.run_id.clone();
        let saved = run.output_dir.join("modelcraft.json").exists();
        if status == RunStatus::Done && !saved {
            status = RunStatus::Failed;
            error = Some(t("Модель не сохранилась.", "The model was not saved.").to_string());
        }
        if let Some(rec) = self.project.runs.iter_mut().find(|r| r.id == id) {
            rec.status = status;
            rec.duration_s = duration;
            rec.metrics = metrics;
            rec.error = error.clone();
        }
        self.project.touch_and_save();
        match status {
            RunStatus::Stopped if !saved => shared.toast(
                ToastKind::Info,
                t(
                    "Обучение остановлено до того, как модель успела чему-то научиться.",
                    "Training was stopped before the model learned anything.",
                ),
            ),
            RunStatus::Done => {
                self.selected_run = Some(id);
                shared.toast(
                    ToastKind::Ok,
                    t("Обучение завершено! Модель сохранена ✔", "Training finished! The model is saved ✔"),
                );
            }
            RunStatus::Stopped => {
                self.selected_run = Some(id);
                shared.toast(
                    ToastKind::Info,
                    t("Обучение остановлено, модель сохранена.", "Training stopped, the model is saved."),
                );
            }
            _ => shared.toast(
                ToastKind::Error,
                tf!("Обучение не удалось: {}", "Training failed: {}", first_line(&error.unwrap_or_default())),
            ),
        }
    }

    /// Applies an automatic fix for a known training error.
    pub fn auto_fix(&mut self, fail: &FailInfo, shared: &mut Shared) {
        match fail.code.as_deref() {
            Some("oom") | Some("killed") | Some("crash") => {
                let is_chat = self.task() == TaskKind::Chat;
                let c = &mut self.project.train;
                c.batch_size = (c.batch_size / 2).max(1);
                c.grad_accum = (c.grad_accum * 2).min(16);
                c.max_length = (c.max_length / 2).max(128);
                c.image_size = c.image_size.min(192);
                if is_chat
                    && shared.hardware.as_ref().map(|h| h.accel == crate::hardware::Accelerator::Cuda).unwrap_or(false)
                {
                    c.use_4bit = true;
                }
                c.customized = true;
                self.project.touch_and_save();
                shared.toast(
                    ToastKind::Info,
                    t(
                        "Настройки облегчены: меньше пакет и длина текста. Запустите обучение снова.",
                        "Settings lightened: smaller batch and text length. Start training again.",
                    ),
                );
            }
            Some("missing_package") => {
                if let Some(p) = &fail.package {
                    shared.start_install(Vec::new(), vec![p.clone()]);
                }
            }
            Some("network") => {
                shared.toast(
                    ToastKind::Info,
                    t(
                        "Проверьте интернет или укажите зеркало Hugging Face в Настройках.",
                        "Check the internet or set a Hugging Face mirror in Settings.",
                    ),
                );
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------ playground & export

    pub fn selected_model_dir(&self) -> Option<PathBuf> {
        let id = self.selected_run.as_ref()?;
        self.project
            .runs
            .iter()
            .find(|r| &r.id == id && r.has_model())
            .map(|r| r.output_dir.clone())
            .filter(|d| d.join("modelcraft.json").exists())
    }

    pub fn start_playground(&mut self, shared: &mut Shared) {
        let Some(dir) = self.selected_model_dir() else { return };
        self.stop_playground();
        match ServeSession::start(&shared.launcher(), &dir, &shared.ctx) {
            Ok(s) => self.serve = Some(s),
            Err(e) => shared.toast(ToastKind::Error, e.to_string()),
        }
    }

    pub fn stop_playground(&mut self) {
        if let Some(mut s) = self.serve.take() {
            s.shutdown();
        }
    }

    pub fn start_export(&mut self, format: &str, label: String, shared: &mut Shared) {
        let Some(dir) = self.selected_model_dir() else { return };
        let dir_s = dir.to_string_lossy().to_string();
        match WorkerProcess::spawn(
            &shared.launcher(),
            &["export", "--model-dir", &dir_s, "--format", format],
            None,
            Some(shared.ctx.clone()),
        ) {
            Ok(proc) => {
                self.export = Some(WorkerJob {
                    label,
                    proc: Some(proc),
                    zip_rx: None,
                    status: t("Подготовка…", "Preparing…").into(),
                    progress: None,
                    result: None,
                })
            }
            Err(e) => shared.toast(ToastKind::Error, e.to_string()),
        }
    }

    /// Downloads a dataset from the Hugging Face Hub into the project's data folder.
    pub fn start_fetch(&mut self, repo: &str, config: &str, split: &str, max_rows: u32, shared: &mut Shared) {
        let out = self.project.data_dir().join("huggingface");
        let out_s = out.to_string_lossy().to_string();
        let max_rows = max_rows.to_string();
        let mut args = vec![
            "fetch-dataset",
            "--repo",
            repo.trim(),
            "--out-dir",
            &out_s,
            "--task",
            self.task().api_name(),
            "--max-rows",
            &max_rows,
        ];
        if !config.trim().is_empty() {
            args.extend(["--config", config.trim()]);
        }
        if !split.trim().is_empty() {
            args.extend(["--split", split.trim()]);
        }
        match WorkerProcess::spawn(&shared.launcher(), &args, None, Some(shared.ctx.clone())) {
            Ok(proc) => {
                self.fetch = Some(WorkerJob {
                    label: repo.trim().to_string(),
                    proc: Some(proc),
                    zip_rx: None,
                    status: t("Подключаемся к Hugging Face…", "Connecting to Hugging Face…").into(),
                    progress: None,
                    result: None,
                })
            }
            Err(e) => shared.toast(ToastKind::Error, e.to_string()),
        }
    }

    pub fn start_zip(&mut self, dest: PathBuf, shared: &Shared) {
        let Some(dir) = self.selected_model_dir() else { return };
        let (tx, rx) = channel();
        let ctx = shared.ctx.clone();
        std::thread::spawn(move || {
            let r = zip_dir(&dir, &dest).map(|_| dest).map_err(|e| e.to_string());
            let _ = tx.send(r);
            ctx.request_repaint();
        });
        self.export = Some(WorkerJob {
            label: t("Архив .zip", "Zip archive").into(),
            proc: None,
            zip_rx: Some(rx),
            status: t("Упаковываем…", "Packing…").into(),
            progress: None,
            result: None,
        });
    }

    // ------------------------------------------------------------------ frame loop

    pub fn poll(&mut self, shared: &mut Shared) {
        if let Some(rx) = &self.report_rx
            && let Ok(result) = rx.try_recv()
        {
            self.report_rx = None;
            match result {
                Ok(report) => {
                    dataset::suggest_mapping(&report, self.task(), &mut self.project.data);
                    self.issues = dataset::validate(&report, self.task(), &self.project.data);
                    self.report = Some(report);
                    self.report_error = None;
                    self.project.touch_and_save();
                    if let Some(step) = self.resume_step.take()
                        && self.can_open(step)
                    {
                        self.step = step;
                    }
                }
                Err(e) => {
                    self.report = None;
                    self.issues.clear();
                    self.report_error = Some(e);
                    self.resume_step = None;
                }
            }
        }
        let finished = self.run.as_mut().map(|r| r.poll()).unwrap_or(false);
        if finished {
            self.on_run_finished(shared);
        }
        if let Some(s) = &mut self.serve {
            s.poll();
        }
        if let Some(f) = &mut self.fetch {
            let was = f.is_running();
            f.poll();
            if was
                && !f.is_running()
                && let Some(Ok(path)) = f.result.clone()
            {
                self.fetch = None;
                self.ui.hf_open = false;
                self.set_data_path(path, shared);
                shared.toast(ToastKind::Ok, t("Набор данных скачан ✔", "Dataset downloaded ✔"));
            }
        }
        if let Some(e) = &mut self.export {
            let was = e.is_running();
            e.poll();
            if was && !e.is_running() {
                match &e.result {
                    Some(Ok(path)) => {
                        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        shared.toast(ToastKind::Ok, tf!("{}: готово ({})", "{}: done ({})", e.label, name));
                    }
                    Some(Err(f)) if f.code.as_deref() == Some("missing_package") => {}
                    Some(Err(f)) => shared.toast(ToastKind::Error, f.msg.clone()),
                    None => {}
                }
            }
        }
    }

    pub fn shutdown(&mut self) {
        self.stop_playground();
        if let Some(f) = &mut self.fetch
            && f.is_running()
        {
            f.cancel();
        }
        if let Some(run) = &mut self.run
            && run.is_running()
        {
            run.kill();
        }
    }
}

fn zip_dir(src: &Path, dest: &Path) -> anyhow::Result<()> {
    use std::io::Write;
    let file = std::fs::File::create(dest)?;
    let mut zip = zip::ZipWriter::new(file);
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated).large_file(true);
    let root_name = src
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".into());
    let mut stack = vec![src.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            let rel = path.strip_prefix(src)?.to_string_lossy().replace('\\', "/");
            if path.is_dir() {
                stack.push(path);
            } else {
                zip.start_file(format!("{root_name}/{rel}"), options)?;
                let mut f = std::fs::File::open(&path)?;
                std::io::copy(&mut f, &mut zip)?;
            }
        }
    }
    zip.finish()?.flush()?;
    Ok(())
}
