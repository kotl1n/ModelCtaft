# Instructions for coding agents

ModelCraft is a cross-platform desktop app (Windows, Linux, macOS) that lets beginners train and
fine-tune AI models without programming. A 6-step wizard: Task → Model → Data → Settings →
Training → Test & export. Read `README.md`, `docs/DESIGN.md` (especially §5.6 "Lessons" and §6
"Architecture") and `docs/USER_GUIDE.md` before changing behaviour. Open tasks: `docs/TODO.md`.

## Stack

- Rust 2024, eframe/egui 0.38, egui_plot. UI in Russian and English.
- Training runs in the Python worker `python/modelcraft_worker` (embedded into the binary), in a
  venv that the app installs with uv. Rust ↔ Python talk JSON Lines — `docs/PROTOCOL.md`.
- Tasks: tables (scikit-learn), texts (BERT), images (torchvision), chat (LoRA / QLoRA).
- Hugging Face models (catalog or `author/model`) and datasets
  (`python/modelcraft_worker/fetch_dataset.py`, panel on the Data step).
- Lab lessons: content in `assets/lessons.json` (the source of truth, edit it directly),
  schema, task auto-checks and progress in `src/lessons.rs`, UI (home cards and the panel next to
  the wizard) in `src/ui/lesson.rs`.

Code map:

- `src/`: `app.rs`, `session.rs` (ProjectSession, SessionUi), `project.rs` (Project, Step,
  Preset, RunRecord), `training.rs`, `playground.rs`, `worker.rs`, `protocol.rs`,
  `python_env.rs`, `hardware.rs`, `catalog.rs` (+ `assets/catalog.json`), `presets.rs`,
  `dataset.rs`, `demo.rs`, `lessons.rs`, `i18n.rs`, `theme.rs`.
- `src/ui/`: `home.rs`, `wizard.rs`, `step_*.rs`, `lesson.rs`, `settings_screen.rs`,
  `widgets.rs`.
- `python/modelcraft_worker/`: `__main__.py` (commands), `task_tabular.py`, `task_text.py`,
  `task_image.py`, `task_chat.py`, `fetch_dataset.py`, `env_info.py`, `events.py`, `common.py`.

## Before every commit

```bash
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
python -m compileall -q python/
PYTHONPATH=python python -u -m modelcraft_worker env   # prints a JSON line with "type": "env"
```

## Rules

1. Every UI string goes through `t("рус", "eng")` or `tf!(...)`. Plain words for beginners.
2. Use only glyphs that egui's bundled fonts have. They lack, for example, 🤗 🗃 🧪 🧠 ✕ (use 🗙
   for "close"). Check with fontTools against
   `~/.cargo/registry/src/*/epaint_default_fonts-0.38.0/fonts/*.ttf`: every non-ASCII,
   non-Cyrillic character in `src/`, `python/` and `assets/*.json` must be in one of their cmaps.
3. Lessons: `metric_at_least` uses the final metrics a run stores — `accuracy`, `f1`, `r2`,
   `mae`, `perplexity` (not `val_*`). Keep `built_in_lessons_parse_and_are_consistent` green.
   Thresholds were measured on CPU with the built-in example data: lesson 1 — 86.7 % in Quick;
   lesson 2 — Quick 88.9 %, Balanced 100 %; lesson 3 — Quick F1 0.66, Balanced 0.82.
4. No network access in tests.
5. Commit messages in English. When behaviour changes, update `README.md` (Russian part and the
   English section), `docs/USER_GUIDE.md` and `docs/DESIGN.md`.
6. Do not open pull requests unless asked.

## Checking the UI without a display

```bash
Xvfb :7 -screen 0 2560x1640x24 &
DISPLAY=:7 WINIT_X11_SCALE_FACTOR=2 MODELCRAFT_HOME=/tmp/mc MODELCRAFT_WORKER_DIR=./python \
  ./target/debug/modelcraft
# clicks: xdotool; screenshots: import -window root shot.png
```

`MODELCRAFT_HOME` keeps settings, the Python runtime and projects in one folder;
`MODELCRAFT_WORKER_DIR` runs the worker from the source tree without rebuilding.

Never tested so far: GPUs (CUDA, ROCm, MPS, QLoRA 4-bit) and running the UI on Windows, macOS and
Wayland. Do not change those paths without hardware to test on — just do not break them.
