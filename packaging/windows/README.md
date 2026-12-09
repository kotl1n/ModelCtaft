# ModelCraft для Windows — упаковка

Сейчас релиз для Windows — это **portable-архив**
`ModelCraft-<версия>-windows-x86_64.zip` (собирается в
[`.github/workflows/release.yml`](../../.github/workflows/release.yml)):

```
ModelCraft-0.1.0-windows-x86_64/
├── ModelCraft.exe   ← один файл, установка не нужна
├── LICENSE
└── README.md
```

* Сборка: `cargo build --release --target x86_64-pc-windows-msvc` с
  `RUSTFLAGS="-C target-feature=+crt-static"` — CRT вкомпилирован статически,
  поэтому на «чистой» Windows не появится ошибка `VCRUNTIME140.dll не найден`.
* Консольного окна нет: в `src/main.rs` стоит
  `#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]`,
  а все дочерние процессы (Python, uv, nvidia-smi, curl) запускаются с флагом
  `CREATE_NO_WINDOW` (`worker::hide_console`).
* Данные программы: `%APPDATA%\ModelCraft\ModelCraft\data` (Python-среда,
  воркер, кэш) и `%APPDATA%\ModelCraft\ModelCraft\config` (`settings.json`).
  Проекты: `Документы\ModelCraft`. Portable-режим: переменная
  `MODELCRAFT_HOME=D:\ModelCraftData`.

Требования: Windows 10 (1809+) или Windows 11, 64-bit. Отрисовка — DirectX 12 /
Vulkan через wgpu, при неудаче автоматически OpenGL; на старых видеокартах и в
виртуальных машинах можно запустить `ModelCraft.exe --gl`.

## Иконка

* `assets/icon.ico` — многоразмерная иконка (16, 20, 24, 32, 40, 48, 64, 128,
  256 px), сгенерирована из `assets/icon.png`:

  ```bash
  python3 - <<'EOF'
  from PIL import Image
  img = Image.open("assets/icon.png").convert("RGBA")
  sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
  frames = [img.resize((s, s), Image.Resampling.LANCZOS) for s in sizes]
  frames[-1].save("assets/icon.ico", format="ICO",
                  sizes=[(s, s) for s in sizes], append_images=frames[:-1])
  EOF
  ```

* Иконка окна и панели задач уже задаётся во время работы
  (`ViewportBuilder::with_icon`, файл `assets/icon-256.png`).
* Иконка самого `.exe` в Проводнике встраивается в `build.rs` через крейт
  [`winresource`](https://crates.io/crates/winresource) — только при сборке на Windows
  (нужен компилятор ресурсов из Windows SDK, он входит в Visual Studio Build Tools).
  Если встроить не удалось, сборка не падает, а выводит предупреждение.
* `--help` и `--version` в релизной сборке печатают текст в консоль, из которой запущена
  программа (`AttachConsole`), хотя своего консольного окна у программы нет.

## Планы

| Что | Зачем | Как |
|-----|-------|-----|
| Установщик | Ярлык в «Пуске», удаление через «Параметры → Приложения» | Inno Setup (просто, per-user в `%LOCALAPPDATA%\Programs\ModelCraft`) или MSI через [`cargo-wix`](https://github.com/volks73/cargo-wix) |
| Удаление данных | Освободить место (Python-среда занимает 0,1–5 ГБ) | Флажок «Удалить Python-среду и настройки» в деинсталляторе → `%APPDATA%\ModelCraft`; проекты не трогаем |
| Подпись кода | Убрать предупреждение SmartScreen «Неизвестный издатель» | Authenticode: Azure Trusted Signing / сертификат OV, или SignPath Foundation для open-source; `signtool sign /fd sha256 /tr <timestamp-url>` в release.yml |
| winget | `winget install ModelCraft` | Манифест в `microsoft/winget-pkgs` после появления установщика |
| ARM64 | Ноутбуки на Snapdragon | Цель `aarch64-pc-windows-msvc` (uv и PyTorch для Windows ARM64 уже существуют, но CUDA там нет) |

## Подсказки для отладки

* Посмотреть вывод программы (она без консоли): соберите debug-версию
  `cargo run` — в debug-сборке консоль есть.
* Антивирус может замедлять установку пакетов Python (тысячи мелких файлов).
  При желании добавьте папку `%APPDATA%\ModelCraft` в исключения Защитника Windows.
* Очень длинные пути: Python-среда лежит в `%APPDATA%\ModelCraft\ModelCraft\data\runtime\venv`.
  Если какой-то пакет не ставится из-за длины пути, включите
  «Длинные пути Win32» (`LongPathsEnabled`) или используйте короткий
  `MODELCRAFT_HOME`, например `C:\MC`.
