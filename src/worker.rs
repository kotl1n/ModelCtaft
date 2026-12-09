//! Running the Python worker as a child process.
//!
//! * stdout → JSON events (see [`crate::protocol`]), stderr → log lines;
//! * graceful stop = a `STOP` file the worker polls between steps (works the
//!   same on Windows, Linux and macOS, unlike signals), then a hard kill;
//! * on Windows the console window of the child is hidden.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use crate::protocol::Event;

/// Hard-kill the worker if it does not stop gracefully within this time.
const STOP_GRACE: Duration = Duration::from_secs(90);

#[derive(Clone, Debug)]
pub struct Launcher {
    pub python: PathBuf,
    pub worker_dir: PathBuf,
    pub env: Vec<(String, String)>,
}

impl Launcher {
    pub fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(&self.python);
        cmd.arg("-u").arg("-m").arg("modelcraft_worker").args(args);
        cmd.current_dir(&self.worker_dir);
        cmd.env("PYTHONPATH", &self.worker_dir);
        for (k, v) in &self.env {
            cmd.env(k, v);
        }
        hide_console(&mut cmd);
        cmd
    }
}

pub fn hide_console(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

#[derive(Debug, Clone)]
pub enum WorkerMsg {
    Event(Event),
    /// A non-JSON line from stdout or stderr.
    Line(String),
    Exited(Option<i32>),
}

pub struct WorkerProcess {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<WorkerMsg>,
    open_streams: usize,
    stream_rx: Receiver<()>,
    stop_file: Option<PathBuf>,
    stop_requested: Option<Instant>,
    /// Exit code and when the exit was noticed (output may still be in the pipes).
    exit_seen: Option<(Option<i32>, Instant)>,
    exited: bool,
}

impl WorkerProcess {
    pub fn spawn(
        launcher: &Launcher,
        args: &[&str],
        stop_file: Option<PathBuf>,
        ctx: Option<egui::Context>,
    ) -> anyhow::Result<WorkerProcess> {
        if let Some(f) = &stop_file {
            let _ = std::fs::remove_file(f);
        }
        let mut cmd = launcher.command(args);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn()?;
        let (tx, rx) = channel();
        let (stream_tx, stream_rx) = channel();
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");
        spawn_reader(stdout, tx.clone(), stream_tx.clone(), ctx.clone(), true);
        spawn_reader(stderr, tx, stream_tx, ctx, false);
        Ok(WorkerProcess {
            stdin: child.stdin.take(),
            child,
            rx,
            open_streams: 2,
            stream_rx,
            stop_file,
            stop_requested: None,
            exit_seen: None,
            exited: false,
        })
    }

    /// Collects everything the worker said since the last call.
    pub fn poll(&mut self) -> Vec<WorkerMsg> {
        let mut out: Vec<WorkerMsg> = self.rx.try_iter().collect();
        while self.stream_rx.try_recv().is_ok() {
            self.open_streams = self.open_streams.saturating_sub(1);
        }
        if !self.exited {
            if let Some(t) = self.stop_requested
                && t.elapsed() > STOP_GRACE
            {
                let _ = self.child.kill();
            }
            if self.exit_seen.is_none()
                && let Ok(Some(status)) = self.child.try_wait()
            {
                self.exit_seen = Some((status.code(), Instant::now()));
            }
            // Wait until the pipes are drained (or a grandchild keeps them open too long).
            if let Some((code, seen)) = self.exit_seen
                && (self.open_streams == 0 || seen.elapsed() > Duration::from_secs(2))
            {
                out.extend(self.rx.try_iter());
                self.exited = true;
                out.push(WorkerMsg::Exited(code));
            }
        }
        out
    }

    pub fn is_running(&self) -> bool {
        !self.exited
    }

    pub fn stop_requested(&self) -> bool {
        self.stop_requested.is_some()
    }

    /// Ask the worker to finish the current step, save and exit.
    pub fn request_stop(&mut self) {
        if let Some(f) = &self.stop_file {
            let _ = std::fs::write(f, b"stop");
        }
        self.stop_requested = Some(Instant::now());
        // A worker blocked on stdin (serve) exits when stdin closes.
        self.stdin = None;
    }

    pub fn kill(&mut self) {
        let _ = self.child.kill();
        self.stop_requested.get_or_insert_with(Instant::now);
    }

    pub fn send(&mut self, value: &serde_json::Value) -> anyhow::Result<()> {
        let stdin = self.stdin.as_mut().ok_or_else(|| anyhow::anyhow!("worker stdin closed"))?;
        writeln!(stdin, "{value}")?;
        stdin.flush()?;
        Ok(())
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        if !self.exited {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn spawn_reader(
    stream: impl std::io::Read + Send + 'static,
    tx: Sender<WorkerMsg>,
    done: Sender<()>,
    ctx: Option<egui::Context>,
    parse_json: bool,
) {
    std::thread::spawn(move || {
        let reader = BufReader::new(stream);
        for line in reader.split(b'\n') {
            let Ok(bytes) = line else { break };
            let text = String::from_utf8_lossy(&bytes).trim_end_matches('\r').to_string();
            // tqdm-style progress bars redraw with \r: keep only the latest state.
            let text = text.rsplit('\r').next().unwrap_or("").to_string();
            if text.trim().is_empty() {
                continue;
            }
            let msg = match parse_json.then(|| Event::parse(&text)).flatten() {
                Some(event) => WorkerMsg::Event(event),
                None => WorkerMsg::Line(text),
            };
            if tx.send(msg).is_err() {
                break;
            }
            if let Some(ctx) = &ctx {
                ctx.request_repaint();
            }
        }
        let _ = done.send(());
        if let Some(ctx) = &ctx {
            ctx.request_repaint();
        }
    });
}

/// Runs a short worker command synchronously and returns its events and output.
pub fn run_to_end(launcher: &Launcher, args: &[&str], timeout: Duration) -> anyhow::Result<(Vec<Event>, String)> {
    let mut proc = WorkerProcess::spawn(launcher, args, None, None)?;
    let start = Instant::now();
    let mut events = Vec::new();
    let mut text = String::new();
    loop {
        for msg in proc.poll() {
            match msg {
                WorkerMsg::Event(e) => events.push(e),
                WorkerMsg::Line(l) => {
                    text.push_str(&l);
                    text.push('\n');
                }
                WorkerMsg::Exited(_) => return Ok((events, text)),
            }
        }
        if start.elapsed() > timeout {
            proc.kill();
            anyhow::bail!("timeout");
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

// The Python worker package, embedded into the binary at compile time (see build.rs).
include!(concat!(env!("OUT_DIR"), "/worker_files.rs"));

fn fnv1a(data: &[u8], mut hash: u64) -> u64 {
    for b in data {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Writes the embedded worker to `dir` if it changed. Developers can point
/// `MODELCRAFT_WORKER_DIR` at `./python` to edit the worker without rebuilding.
pub fn install_worker(dir: &Path) -> anyhow::Result<PathBuf> {
    if let Ok(dev) = std::env::var("MODELCRAFT_WORKER_DIR") {
        return Ok(PathBuf::from(dev));
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (name, content) in WORKER_FILES {
        hash = fnv1a(name.as_bytes(), hash);
        hash = fnv1a(content.as_bytes(), hash);
    }
    let stamp = format!("{hash:016x}");
    let stamp_file = dir.join(".stamp");
    if std::fs::read_to_string(&stamp_file).ok().as_deref() == Some(stamp.as_str()) {
        return Ok(dir.to_path_buf());
    }
    for (name, content) in WORKER_FILES {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, content)?;
    }
    std::fs::write(stamp_file, stamp)?;
    Ok(dir.to_path_buf())
}
