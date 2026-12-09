# Как помочь ModelCraft

Спасибо, что хотите помочь! ModelCraft делается для людей, которые никогда не обучали нейросети,
поэтому любое улучшение понятности ценно не меньше нового кода.

## Чем можно помочь

- **Сообщить о проблеме** — [Issues](https://github.com/kotl1n/ModelCtaft/issues): что делали,
  что ожидали, что произошло. Приложите версию (⚙ Настройки → «О программе»), систему,
  видеокарту и текст из «Подробностей» карточки ошибки или `runs/<дата-время>/train.log`.
- **Проверить на своём железе** — особенно редкие сочетания: AMD + ROCm, Intel Mac, тайловые WM,
  виртуальные машины. Чек-лист — в [DESIGN.md, раздел «Тестирование»](docs/DESIGN.md#13-тестирование).
- **Улучшить тексты** интерфейса и документации: если формулировка непонятна новичку — это баг.
- **Добавить модель в каталог** — [`assets/catalog.json`](assets/catalog.json) (см. ниже).
- **Код** — Rust-интерфейс (`src/`) или Python-воркер (`python/`).

## Подготовка

```bash
git clone https://github.com/kotl1n/ModelCtaft.git
cd ModelCtaft
cargo run                                   # debug-сборка
MODELCRAFT_WORKER_DIR=./python cargo run    # Python-воркер прямо из исходников
MODELCRAFT_HOME=/tmp/mc-clean cargo run     # «чистая» установка в отдельной папке
```

Требования к сборке — в [README](README.md#сборка-из-исходников).

## Перед отправкой изменений

```bash
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test
python -m compileall -q python/
PYTHONPATH=python python -m modelcraft_worker env
```

Всё это же проверяет CI ([ci.yml](.github/workflows/ci.yml)) на Linux, Windows и macOS.

## Правила

- **Тексты интерфейса — на двух языках** прямо в коде: `t("По-русски", "In English")`.
  Пишите так, чтобы понял человек, впервые услышавший слово «нейросеть»: без жаргона, с советом,
  что делать дальше.
- **Поток интерфейса не блокируется.** Всё долгое (файлы, процессы, сеть) — в фоновом потоке
  с `mpsc` и `ctx.request_repaint()`.
- **Никаких лишних окон ОС.** Диалоги и подтверждения — внутри главного окна.
- **Протокол Rust ↔ Python** описан в [docs/PROTOCOL.md](docs/PROTOCOL.md). Меняете события или
  конфиг — обновите документ и обе стороны в одном изменении.
- **Файлы воркера встраиваются в бинарник автоматически**: `build.rs` собирает все `.py` из
  `python/modelcraft_worker/` в `WORKER_FILES`. Подпапки не поддерживаются — держите пакет плоским.
- **Python-воркер**: в stdout — только JSON-события (`events.emit`), ошибки — через
  `FriendlyError` с понятным текстом и кодом. Поддерживаем Python 3.10+.
- Кроссплатформенность: пути — через `Path`, процессы — через `worker::hide_console`,
  никаких сигналов (остановка — файл `STOP`).

## Добавление модели в каталог

Каждая запись в `assets/catalog.json`:

```jsonc
{
  "task": "chat",                         // chat | text_classification | image_classification | tabular
  "id": "Qwen/Qwen2.5-0.5B-Instruct",     // id на Hugging Face (или имя torchvision / sklearn)
  "name": "Qwen2.5 · 0.5B",
  "params": "0.5B", "download_gb": 1.0, "languages": ["RU", "EN", "+27"],
  "gpu_gb": 3.5,                          // память видеокарты для обучения в 16 бит
  "gpu_4bit_gb": 2.5,                     // … со сжатием 4-bit (только NVIDIA), необязательно
  "ram_gb": 8,                            // ОЗУ для обучения на процессоре
  "cpu_friendly": true,                   // реально ли обучить на CPU за минуты–час
  "recommended": true,
  "license": "Apache-2.0",
  "desc": { "ru": "…", "en": "…" }
}
```

Требования: открытая лицензия, без `trust_remote_code`, модель не «закрытая» (gated), цифры
памяти проверены реальным обучением в режиме «⚖ Сбалансированно». Для проверки без пересборки
положите изменённый каталог в папку настроек как `catalog.json`.

## Выпуск версии

1. Поднимите `version` в `Cargo.toml` (и `__version__` в `python/modelcraft_worker/__init__.py`).
2. Создайте и отправьте тег: `git tag v0.2.0 && git push origin v0.2.0`.
3. [release.yml](.github/workflows/release.yml) соберёт архивы для всех систем и опубликует
   релиз. Тег с суффиксом (`v0.2.0-beta.1`) создаёт пре-релиз.

Отправляя изменения, вы соглашаетесь распространять их под лицензией [MIT](LICENSE).
