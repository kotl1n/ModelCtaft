# ModelCraft

**Обучите свою нейросеть — без программирования.**

[![CI](https://github.com/kotl1n/ModelCtaft/actions/workflows/ci.yml/badge.svg)](https://github.com/kotl1n/ModelCtaft/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

ModelCraft — настольное приложение для Windows, Linux и macOS, которое шаг за
шагом проводит новичка через обучение собственной модели ИИ: выберите задачу,
модель и данные, нажмите «Начать обучение» — и через несколько минут проверьте
результат прямо в программе. Ни строчки кода, ни установки Python вручную, ни
командной строки.

![Главный экран ModelCraft](docs/screenshots/home.png)

| Обучение | Проверка: дообученная модель против исходной |
|---|---|
| ![Шаг «Обучение»](docs/screenshots/train.png) | ![Шаг «Проверка»](docs/screenshots/test.png) |
| **Уроки-лабораторные** | **Теория рядом с практикой** |
| ![Уроки на главном экране](docs/screenshots/lessons.png) | ![Лабораторная: теория, задания и вопрос рядом с мастером](docs/screenshots/lesson.png) |

*English version — [below](#english).*

---

## Возможности

- **4 задачи** на выбор:
  - 💬 **Чат-бот / ассистент** — дообучение языковой модели (LoRA, на NVIDIA — QLoRA 4-bit) на ваших вопросах и ответах;
  - 🏷 **Сортировка текстов** — спам / не спам, тональность отзывов, темы обращений;
  - 🖼 **Распознавание картинок** — разложите фото по папкам-категориям, и модель научится их различать;
  - 📊 **Прогноз по таблице** — Excel или CSV: уйдёт ли клиент, цена квартиры, сдаст ли студент экзамен.
- **🎓 Уроки-лабораторные** — учат не только модель, но и человека. Каждый урок — настоящее
  обучение модели, а рядом с мастером открыта панель с теорией *именно того шага*, на котором вы
  находитесь: термины, формулы, подсказки. Задания практики отмечаются сами, когда вы их
  выполняете в программе («получите точность выше 80%», «обучите ещё раз в другом режиме и
  сравните»), а в конце раздела — вопрос с разбором ответа. 4 урока: таблицы и деревья решений,
  картинки и перенос обучения, тексты и трансформеры, дообучение языковой модели (LoRA).
- **Мастер из 6 шагов**: Задача → Модель → Данные → Настройка → Обучение → Проверка и экспорт.
  Кнопка «Далее» не пустит дальше, пока шаг не готов, и объяснит почему.
- **Подбор под ваш компьютер.** Программа сама определяет процессор, память и видеокарту
  и для каждой модели показывает: ✔ подходит / ✔ подходит со сжатием 4-bit / ✔ пойдёт на процессоре /
  ⚠ будет долго / ✖ не хватит памяти. Лучшая модель предлагается автоматически.
- **Примеры данных в один клик** — «✨ Взять пример»: таблица студентов, отзывы о товарах,
  бот кофейни «Лунный кофе», картинки с фигурами. Можно пройти весь путь, не имея своих данных.
- **Наборы данных с Hugging Face** — «🌐 С Hugging Face»: готовые подборки под каждую задачу
  (отзывы «Кинопоиска», рукописные цифры MNIST, диалоги на русском…) или любой набор по названию.
  ModelCraft скачает его, возьмёт случайную часть нужного размера и сохранит обычным CSV / JSONL /
  папками с картинками. Модели тоже берутся с Hugging Face: из каталога или любая по `автор/модель`.
- **Проверка данных до обучения**: формат, кодировка (в том числе CSV из русского Excel в
  Windows-1251), разделитель, предпросмотр, автоподбор столбцов, баланс категорий и понятные
  сообщения о проблемах.
- **Режимы вместо гиперпараметров**: ⚡ Быстрая проверка · ⚖ Сбалансированно · 🏆 Максимальное качество,
  с оценкой времени. Для опытных — «Расширенные настройки» с подсказками простыми словами.
- **Наглядное обучение**: прогресс, оставшееся время, живые графики ошибки и точности,
  объяснение («Ошибка уменьшается — модель учится ✔», предупреждение о переобучении),
  кнопка «⏹ Остановить и сохранить».
- **Понятные ошибки** с кнопкой «🔧 Исправить автоматически» (например, при нехватке памяти —
  меньше пакет и длина текста, сжатие 4-bit).
- **Проверка и экспорт**: чат с моделью (и сравнение с исходной), вероятности для текста и
  картинок, форма для табличного прогноза, матрица ошибок и важность признаков; экспорт в .zip,
  объединённая модель + `Modelfile` для Ollama, ONNX, готовый Python-код для использования модели.
- **Всё локально и приватно**: данные и модели не покидают компьютер.
  Сеть нужна только чтобы скачать Python, библиотеки и базовые модели.
- **Один файл программы.** Python, PyTorch и библиотеки ModelCraft ставит сам — в свою папку
  и только то, что нужно для выбранной задачи. Удалить их можно одной кнопкой в Настройках.
- Русский и английский интерфейс, светлая и тёмная темы, масштаб интерфейса;
  дружит с тайловыми оконными менеджерами (i3, sway, Hyprland, bspwm…) на X11 и Wayland.

## Что можно обучить

| Задача | Ваши данные | Модели | Пример |
|--------|-------------|--------|--------|
| 💬 Чат-бот | Таблица «вопрос → ответ», JSONL-диалоги, инструкции (Alpaca) или просто текст | Qwen2.5 0.5B / 1.5B / 7B, Qwen3 1.7B / 4B, SmolLM2 135M / 360M | Бот поддержки магазина |
| 🏷 Тексты | Таблица: текст + категория | ruBERT-tiny2, DistilBERT (EN / multilingual), ruBERT base, XLM-RoBERTa base | Тональность отзывов |
| 🖼 Картинки | Папка, в ней по папке на категорию | MobileNet V3, EfficientNet-B0, ResNet-50, ConvNeXt-Tiny, ViT-B/16 | Брак на производстве |
| 📊 Таблицы | Excel / CSV + столбец, который нужно предсказать | Gradient Boosting, Random Forest, линейная модель | Цена квартиры |

Подробно о подготовке данных — в [руководстве пользователя](docs/USER_GUIDE.md).

## Системные требования

|  | Windows | Linux | macOS |
|--|---------|-------|-------|
| Система | Windows 10 (1809+) или 11, 64-bit | x86_64, glibc ≥ 2.35 (Ubuntu 22.04+, Debian 12+, Fedora 36+, Arch…), X11 или Wayland | macOS 11 Big Sur и новее |
| Процессор | x86-64 | x86-64 | Apple Silicon (M1 и новее) или Intel |
| Память | от 8 ГБ, комфортно 16 ГБ+ | от 8 ГБ, комфортно 16 ГБ+ | от 8 ГБ, комфортно 16 ГБ+ |
| Ускорение обучения | NVIDIA (CUDA) | NVIDIA (CUDA), AMD (ROCm) | Apple GPU (Metal / MPS) на Apple Silicon |
| Без ускорения | AMD / Intel — обучение на процессоре | Intel и др. — на процессоре | Intel Mac — на процессоре |
| Отрисовка окна | DirectX 12 / Vulkan, запасной — OpenGL | Vulkan, запасной — OpenGL | Metal |

Видеокарта не обязательна: таблицы, тексты, картинки и маленькие чат-модели обучаются и на
процессоре. Для больших чат-моделей (1.5B+) нужна видеокарта.

**Место на диске** (объём загрузки; на диске после распаковки примерно в 1,5–2 раза больше):

| Задача | Компоненты Python | Базовая модель |
|--------|-------------------|----------------|
| 📊 Таблицы | ≈ 0,15 ГБ | — |
| 🖼 Картинки | + PyTorch: ≈ 0,3 ГБ (процессор), ≈ 0,4 ГБ (Apple), ≈ 3 ГБ (NVIDIA), ≈ 4,5 ГБ (AMD ROCm) | 0,02–0,33 ГБ |
| 🏷 Тексты | + Transformers ≈ 0,1 ГБ | 0,12–1,1 ГБ |
| 💬 Чат-бот | + LoRA ≈ 0,02–0,2 ГБ | 0,27–15 ГБ |

**Интернет** нужен при первом обучении (скачать uv, Python, библиотеки и модель); дальше можно
работать офлайн (Настройки → «Офлайн-режим»).

## Быстрый старт

### Готовая сборка

Скачайте архив для своей системы на странице
[**Releases**](https://github.com/kotl1n/ModelCtaft/releases):

- **Windows** — `ModelCraft-…-windows-x86_64.zip`: распакуйте и запустите `ModelCraft.exe`.
  Если появится окно SmartScreen «Windows защитила ваш компьютер» — «Подробнее» → «Выполнить в любом случае»
  (программа пока не подписана сертификатом).
- **Linux** — `ModelCraft-…-linux-x86_64.tar.gz`:
  ```bash
  tar xzf ModelCraft-*-linux-x86_64.tar.gz
  cd ModelCraft-*-linux-x86_64
  ./install.sh          # ярлык в меню приложений; или просто ./modelcraft
  ```
- **macOS** — `ModelCraft-…-macos-arm64.zip` (Apple Silicon) или `…-macos-x86_64.zip` (Intel):
  распакуйте и перенесите `ModelCraft.app` в «Программы». При первом запуске macOS скажет, что
  не может проверить разработчика: откройте «Системные настройки» → «Конфиденциальность и
  безопасность» → «Всё равно открыть».

Дальше — нажмите **«＋ Новый проект»** и следуйте подсказкам. Пошаговое руководство:
[docs/USER_GUIDE.md](docs/USER_GUIDE.md).

### Сборка из исходников

Нужен [Rust](https://rustup.rs) 1.95 или новее и компилятор C (для TLS-библиотеки):

| Система | Что установить |
|---------|----------------|
| Linux | `gcc` или `clang` (Debian / Ubuntu: `sudo apt install build-essential`; Fedora: `sudo dnf install gcc`). Пакеты `-dev` для X11 / Wayland / Vulkan **не нужны** — библиотеки окна загружаются во время работы. |
| Windows | Visual Studio Build Tools с компонентом «Разработка классических приложений на C++». NASM ставить не нужно: в `.cargo/config.toml` уже задано `AWS_LC_SYS_PREBUILT_NASM=1`. |
| macOS | Xcode Command Line Tools: `xcode-select --install` |

```bash
git clone https://github.com/kotl1n/ModelCtaft.git
cd ModelCtaft
cargo build --release
./target/release/modelcraft          # Windows: target\release\modelcraft.exe
```

Установка собранной версии:

- Linux: `packaging/linux/install.sh` — бинарник в `~/.local/bin`, ярлык и иконки (удаление: `--uninstall`);
- macOS: `packaging/macos/build_app.sh` — соберёт `dist/ModelCraft.app` (с иконкой и ad-hoc подписью).

### Параметры запуска

```
modelcraft [--gl] [--x11] [--version] [--help]

  --gl        отрисовка через OpenGL (старые видеокарты, виртуальные машины, удалённый рабочий стол)
  --x11       Linux: игнорировать Wayland и работать через X11 / XWayland
  --version   показать версию
```

Переменные окружения: `MODELCRAFT_HOME` (все данные и настройки в одной папке — portable-режим),
`MODELCRAFT_RENDERER=gl` (то же, что `--gl`), `MODELCRAFT_WORKER_DIR` (для разработчиков, см. ниже).

## Как это устроено

```
┌────────────────────────────┐   JSON Lines    ┌─────────────────────────────┐
│  ModelCraft (Rust, egui)   │ ──── stdin ───▶ │ Python-воркер               │
│  окно, мастер, проверка    │ ◀─── stdout ─── │ modelcraft_worker           │
│  данных, графики, uv       │                 │ scikit-learn · PyTorch ·    │
└────────────────────────────┘                 │ transformers · peft         │
                                               └─────────────────────────────┘
```

- Интерфейс — один исполняемый файл на Rust ([egui](https://github.com/emilk/egui) / eframe).
  Он работает сразу, без Python: определяет железо, проверяет данные, рисует мастер.
- Обучение выполняет небольшой Python-пакет `modelcraft_worker`, встроенный в программу.
  При первом обучении ModelCraft скачивает [uv](https://github.com/astral-sh/uv), с его помощью
  ставит Python 3.12 в изолированное окружение и добавляет библиотеки только для выбранной
  задачи (с правильной сборкой PyTorch под вашу видеокарту).
- Rust и Python общаются JSON-сообщениями построчно — см. [docs/PROTOCOL.md](docs/PROTOCOL.md).

Подробности архитектуры, все экраны и решения — в [docs/DESIGN.md](docs/DESIGN.md).

## Структура репозитория

```
ModelCtaft/
├── Cargo.toml, Cargo.lock      # Rust-проект (бинарник modelcraft)
├── build.rs                    # встраивает Python-воркер в бинарник
├── src/                        # интерфейс и логика на Rust
│   ├── main.rs                 #   запуск, параметры командной строки, выбор рендерера
│   ├── app.rs, session.rs      #   состояние приложения и открытого проекта
│   ├── ui/                     #   экраны: главная, мастер (шаги), настройки, виджеты
│   ├── training.rs             #   один запуск обучения: конфиг, события, журнал
│   ├── playground.rs           #   «песочница»: модель загружена и отвечает на запросы
│   ├── worker.rs, protocol.rs  #   запуск Python-воркера и протокол JSON Lines
│   ├── python_env.rs           #   управляемый Python: uv, venv, профили пакетов
│   ├── hardware.rs             #   CPU / RAM / GPU / диск без Python
│   ├── catalog.rs, presets.rs  #   каталог моделей, совместимость, режимы обучения
│   ├── dataset.rs, demo.rs     #   проверка данных, примеры данных
│   ├── lessons.rs              #   уроки-лабораторные: содержание, автопроверка заданий, прогресс
│   ├── project.rs, settings.rs, paths.rs, i18n.rs, theme.rs
├── python/modelcraft_worker/   # Python-воркер (встраивается в бинарник)
├── assets/                     # catalog.json (каталог моделей), lessons.json (уроки), иконки
├── docs/                       # DESIGN.md, USER_GUIDE.md, PROTOCOL.md, screenshots/
├── packaging/                  # linux/ (.desktop, install.sh), macos/ (build_app.sh), windows/
└── .github/workflows/          # ci.yml, release.yml
```

## Для разработчиков

```bash
cargo test                                  # модульные тесты (каталог, данные, пресеты, протокол…)
cargo clippy --all-targets -- -D warnings   # как в CI
cargo fmt --all

# Правка Python-воркера без пересборки Rust:
MODELCRAFT_WORKER_DIR=./python cargo run

# Отдельная «чистая» установка (данные, venv и настройки в одной папке):
MODELCRAFT_HOME=/tmp/mc-test cargo run

# Проверка воркера без интерфейса:
PYTHONPATH=python python -m modelcraft_worker env
```

- Каталог моделей — [`assets/catalog.json`](assets/catalog.json). Его можно переопределить без
  пересборки, положив свой `catalog.json` в папку настроек (`~/.config/modelcraft/` на Linux,
  `%APPDATA%\ModelCraft\ModelCraft\config\` на Windows,
  `~/Library/Application Support/org.ModelCraft.ModelCraft/` на macOS).
- Строки интерфейса живут прямо в коде: `t("По-русски", "In English")`.
- Релиз: поднимите `version` в `Cargo.toml`, создайте тег `vX.Y.Z` и отправьте его —
  [release.yml](.github/workflows/release.yml) соберёт архивы для всех систем и опубликует релиз.

Как предложить изменения — [CONTRIBUTING.md](CONTRIBUTING.md).

## Документация

- [Руководство пользователя](docs/USER_GUIDE.md) — пошагово, подготовка данных, частые вопросы.
- [Дизайн и архитектура](docs/DESIGN.md) — принципы, экраны, устройство программы, планы.
- [Протокол Rust ↔ Python](docs/PROTOCOL.md).
- [Упаковка для Windows](packaging/windows/README.md).
- [Открытые задачи](docs/TODO.md) и [правила для ИИ-агентов](AGENTS.md) (сборка, проверки, соглашения).

## Лицензия

[MIT](LICENSE) © 2026 ModelCraft contributors.

Базовые модели, которые скачивает программа, распространяются под собственными лицензиями
(Apache-2.0, MIT, BSD-3-Clause — указаны на карточке каждой модели). Проверьте лицензию,
прежде чем использовать обученную модель в коммерческих целях.

---

<a id="english"></a>

## English

**ModelCraft** is a cross-platform desktop app (Windows, Linux, macOS) that lets complete
beginners train and fine-tune AI models without writing code. A 6-step wizard — *Task → Model →
Data → Settings → Training → Test & export* — guides you, checks your data, picks a model that
fits your hardware and explains every step in plain language.

- **Tasks:** chat bot / assistant (LoRA / QLoRA fine-tuning of Qwen2.5, Qwen3, SmolLM2),
  text classification (ruBERT-tiny2, DistilBERT, XLM-R…), image recognition (MobileNet V3,
  EfficientNet, ResNet-50, ConvNeXt, ViT) and table prediction (gradient boosting, random forest,
  linear models).
- **Lab lessons:** four lessons where you train a real model while a side panel explains the
  theory of the very step you are on; practice tasks tick themselves off as you do them in the
  app, and each section ends with a question with an explained answer (tables & decision trees,
  images & transfer learning, texts & transformers, LLM fine-tuning with LoRA).
- **Beginner-friendly:** one-click example datasets, Hugging Face datasets and models by name, data validation with friendly messages,
  presets instead of hyper-parameters, live charts with interpretation, automatic fixes for
  common errors (e.g. out of memory), a playground to try the model, export to zip / ONNX /
  Ollama.
- **Hardware-aware:** detects CPU, RAM and GPU (NVIDIA CUDA, AMD ROCm on Linux, Apple Silicon
  MPS) and marks which models will fit.
- **Local & private:** your data never leaves your computer. The app installs its own Python
  runtime (via [uv](https://github.com/astral-sh/uv)) into its data folder, only with the
  packages the chosen task needs; "Delete environment" in Settings removes it.
- **One binary** written in Rust (egui/eframe), plays well with tiling window managers on X11
  and Wayland. UI in Russian and English.

**Get it:** download an archive from [Releases](https://github.com/kotl1n/ModelCtaft/releases)
(Windows `.zip`, Linux `.tar.gz` with `install.sh`, macOS `.app` in a `.zip`), or build from
source with Rust 1.95+: `cargo build --release`. No `-dev` system packages are needed on Linux;
on Windows NASM is not needed (`.cargo/config.toml` sets `AWS_LC_SYS_PREBUILT_NASM=1`).

**Run options:** `--gl` (OpenGL renderer), `--x11` (force X11/XWayland on Linux), `--version`,
`--help`. Environment: `MODELCRAFT_HOME` (portable data folder), `MODELCRAFT_RENDERER=gl`,
`MODELCRAFT_WORKER_DIR=./python` (develop the Python worker without rebuilding).

Docs (in Russian): [user guide](docs/USER_GUIDE.md), [design & architecture](docs/DESIGN.md),
[Rust ↔ Python protocol](docs/PROTOCOL.md). License: [MIT](LICENSE).
