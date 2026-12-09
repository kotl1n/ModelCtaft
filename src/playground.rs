//! A long-running `serve` worker that keeps the trained model loaded so the
//! user can try it interactively (chat, predict text / image / table row).

use std::collections::VecDeque;
use std::path::Path;

use serde_json::{Value, json};

use crate::i18n::t;
use crate::protocol::Event;
use crate::training::FailInfo;
use crate::worker::{Launcher, WorkerMsg, WorkerProcess};

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// The answer of the original (not fine-tuned) model, for comparison.
    pub base_content: Option<String>,
}

#[derive(Clone, Debug)]
enum Pending {
    Predict,
    /// Index of the assistant message to fill; `true` = base model answer.
    Chat {
        index: usize,
        base: bool,
    },
}

pub struct ServeSession {
    proc: WorkerProcess,
    pub info: Option<Value>,
    pub status: String,
    pub error: Option<FailInfo>,
    pub request_error: Option<String>,
    pub download: Option<(u64, u64)>,
    next_id: u64,
    pending: Option<(u64, Pending)>,
    queue: VecDeque<(Value, Pending)>,
    pub chat: Vec<ChatMessage>,
    pub result: Option<Value>,
    pub logs: Vec<String>,
}

impl ServeSession {
    pub fn start(launcher: &Launcher, model_dir: &Path, ctx: &egui::Context) -> anyhow::Result<ServeSession> {
        let dir = model_dir.to_string_lossy().to_string();
        let proc = WorkerProcess::spawn(launcher, &["serve", "--model-dir", &dir], None, Some(ctx.clone()))?;
        Ok(ServeSession {
            proc,
            info: None,
            status: t("Загружаем модель…", "Loading the model…").into(),
            error: None,
            request_error: None,
            download: None,
            next_id: 1,
            pending: None,
            queue: VecDeque::new(),
            chat: Vec::new(),
            result: None,
            logs: Vec::new(),
        })
    }

    pub fn is_ready(&self) -> bool {
        self.info.is_some() && self.proc.is_running()
    }

    pub fn is_busy(&self) -> bool {
        self.pending.is_some() || !self.queue.is_empty()
    }

    pub fn is_alive(&self) -> bool {
        self.proc.is_running()
    }

    pub fn poll(&mut self) {
        for msg in self.proc.poll() {
            match msg {
                WorkerMsg::Event(e) => self.on_event(e),
                WorkerMsg::Line(l) => {
                    self.logs.push(l);
                    if self.logs.len() > 500 {
                        self.logs.drain(..100);
                    }
                }
                WorkerMsg::Exited(_) => {
                    if self.error.is_none() && self.info.is_none() {
                        self.error = Some(FailInfo {
                            msg: t("Не удалось загрузить модель.", "Could not load the model.").into(),
                            detail: Some(self.logs.iter().rev().take(20).rev().cloned().collect::<Vec<_>>().join("\n")),
                            ..Default::default()
                        });
                    }
                    self.pending = None;
                }
            }
        }
        if self.pending.is_none() && self.is_ready() {
            self.send_next();
        }
    }

    fn on_event(&mut self, e: Event) {
        match e {
            Event::Ready { info } => {
                self.info = Some(info);
                self.status.clear();
                self.download = None;
            }
            Event::Stage { msg, .. } => self.status = msg,
            Event::Download { done, total, .. } => self.download = Some((done, total)),
            Event::Log { msg, .. } => self.logs.push(msg),
            Event::Token { id, text } => {
                if let Some((pid, Pending::Chat { index, base })) = &self.pending
                    && *pid == id
                    && let Some(m) = self.chat.get_mut(*index)
                {
                    if *base {
                        m.base_content.get_or_insert_with(String::new).push_str(&text);
                    } else {
                        m.content.push_str(&text);
                    }
                }
            }
            Event::Result { id, data } => {
                if let Some((pid, pending)) = self.pending.take() {
                    if pid != id {
                        self.pending = Some((pid, pending));
                        return;
                    }
                    match pending {
                        Pending::Predict => self.result = Some(data),
                        Pending::Chat { index, base } => {
                            if let (Some(m), Some(text)) = (self.chat.get_mut(index), data["text"].as_str()) {
                                if base {
                                    m.base_content = Some(text.to_string());
                                } else {
                                    m.content = text.to_string();
                                }
                            }
                        }
                    }
                }
            }
            Event::Error { msg, hint, detail, code, package, id } => {
                if id.is_some() {
                    self.request_error = Some(match &hint {
                        Some(h) => format!("{msg}\n{h}"),
                        None => msg,
                    });
                    self.pending = None;
                } else {
                    self.error = Some(FailInfo { msg, code, hint, detail, package });
                }
            }
            _ => {}
        }
    }

    fn send_next(&mut self) {
        while let Some((mut request, pending)) = self.queue.pop_front() {
            let id = self.next_id;
            self.next_id += 1;
            request["id"] = json!(id);
            match self.proc.send(&request) {
                Ok(()) => {
                    self.pending = Some((id, pending));
                    return;
                }
                Err(e) => self.request_error = Some(e.to_string()),
            }
        }
    }

    pub fn predict(&mut self, input: Value) {
        self.request_error = None;
        self.result = None;
        self.queue.push_back((json!({"op": "predict", "input": input}), Pending::Predict));
    }

    /// Adds a user message and requests the answer (and optionally the base model's answer).
    pub fn chat(&mut self, text: String, temperature: f32, max_new_tokens: u32, compare: bool) {
        self.request_error = None;
        self.chat.push(ChatMessage { role: "user".into(), content: text, base_content: None });
        let messages: Vec<Value> = self.chat.iter().map(|m| json!({"role": m.role, "content": m.content})).collect();
        self.chat.push(ChatMessage { role: "assistant".into(), content: String::new(), base_content: None });
        let index = self.chat.len() - 1;
        let input = |use_adapter: bool| {
            json!({"op": "chat", "input": {
                "messages": messages,
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "use_adapter": use_adapter,
            }})
        };
        self.queue.push_back((input(true), Pending::Chat { index, base: false }));
        if compare {
            self.queue.push_back((input(false), Pending::Chat { index, base: true }));
        }
    }

    pub fn shutdown(&mut self) {
        let _ = self.proc.send(&json!({"id": 0, "op": "shutdown"}));
        self.proc.request_stop();
    }
}

impl Drop for ServeSession {
    fn drop(&mut self) {
        self.shutdown();
    }
}
