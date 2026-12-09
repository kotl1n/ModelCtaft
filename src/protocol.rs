//! JSON-lines protocol between the Rust UI and the Python worker.
//!
//! The worker prints one JSON object per line on stdout. Anything that is not
//! JSON (warnings from libraries, progress bars) is shown in the log as-is.
//! Requests to the long-running `serve` process go the other way, via stdin.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Log {
        #[serde(default)]
        level: String,
        msg: String,
    },
    /// A named phase: "download", "prepare", "train", "evaluate", "save".
    Stage {
        stage: String,
        #[serde(default)]
        msg: String,
    },
    Progress {
        step: u64,
        total: u64,
        #[serde(default)]
        epoch: Option<f64>,
        #[serde(default)]
        loss: Option<f64>,
        #[serde(default)]
        lr: Option<f64>,
        #[serde(default)]
        eta_s: Option<f64>,
    },
    Metric {
        name: String,
        value: f64,
        #[serde(default)]
        step: Option<u64>,
        #[serde(default)]
        epoch: Option<f64>,
    },
    /// Model download progress (bytes).
    Download {
        #[serde(default)]
        file: String,
        done: u64,
        total: u64,
    },
    Done {
        output_dir: String,
        #[serde(default)]
        metrics: BTreeMap<String, f64>,
        #[serde(default)]
        stopped: bool,
    },
    Error {
        msg: String,
        /// Machine-readable reason: `oom`, `missing_package`, `download`, `gated`, `data`…
        #[serde(default)]
        code: Option<String>,
        #[serde(default)]
        hint: Option<String>,
        #[serde(default)]
        detail: Option<String>,
        #[serde(default)]
        id: Option<u64>,
        #[serde(default)]
        package: Option<String>,
    },
    /// Result of `env` command.
    Env { data: serde_json::Value },
    /// `serve`: the model is loaded and ready.
    Ready {
        #[serde(default)]
        info: serde_json::Value,
    },
    /// `serve`: a streamed piece of generated text.
    Token { id: u64, text: String },
    /// `serve`: the answer to a request.
    Result { id: u64, data: serde_json::Value },
}

impl Event {
    pub fn parse(line: &str) -> Option<Event> {
        let line = line.trim();
        if !line.starts_with('{') {
            return None;
        }
        serde_json::from_str(line).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events() {
        let e = Event::parse(r#"{"type":"progress","step":3,"total":10,"loss":1.5}"#).unwrap();
        assert!(matches!(e, Event::Progress { step: 3, total: 10, loss: Some(_), .. }));
        let e = Event::parse(r#"{"type":"error","msg":"x","code":"oom"}"#).unwrap();
        assert!(matches!(e, Event::Error { code: Some(_), .. }));
        assert!(Event::parse("Some warning from a library").is_none());
        assert!(Event::parse(r#"{"type":"unknown_kind"}"#).is_none());
    }
}
