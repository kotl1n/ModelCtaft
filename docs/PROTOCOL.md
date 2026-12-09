# Протокол Rust UI ↔ Python worker

Интерфейс (Rust, `src/`) никогда не импортирует Python. Он запускает воркер как
дочерний процесс и обменивается с ним **JSON Lines** (один JSON-объект на строку).

```
python -u -m modelcraft_worker env
python -u -m modelcraft_worker train  --config <run_dir>/config.json
python -u -m modelcraft_worker serve  --model-dir <run_dir>/model
python -u -m modelcraft_worker export --model-dir <run_dir>/model --format <fmt>
python -u -m modelcraft_worker fetch-dataset --repo <автор/набор> --out-dir <project>/data/huggingface \
       --task <task> [--config C] [--split S] [--max-rows N] [--stop-file F]
```

* `stdout` — только JSON-события (воркер подменяет `sys.stdout` на `stderr`,
  поэтому `print()` библиотек не ломает протокол).
* `stderr` — обычный лог (предупреждения библиотек, tqdm) — показывается во вкладке «Журнал».
* `stdin` — запросы к `serve`.
* Остановка: UI создаёт файл `stop_file`; воркер проверяет его между шагами,
  сохраняет модель и завершается с `done` + `"stopped": true`. Через 90 с UI убивает процесс.

Переменные окружения, которые выставляет UI: `PYTHONPATH=<worker_dir>`, `PYTHONUNBUFFERED=1`,
`PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1`, `MODELCRAFT_LANG=ru|en`, `MODELCRAFT_DATA`,
`TOKENIZERS_PARALLELISM=false`, `PYTORCH_ENABLE_MPS_FALLBACK=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1`,
опционально `HF_TOKEN`, `HF_ENDPOINT` (зеркало), `HF_HUB_OFFLINE=1`.

## 1. Конфиг обучения (`train --config`)

```jsonc
{
  "task": "tabular" | "image_classification" | "text_classification" | "chat",
  "model_id": "hist_gb" | "random_forest" | "linear"            // tabular
            | "mobilenet_v3_large" | "efficientnet_b0" | "resnet50" | "convnext_tiny" | "vit_b_16" // torchvision
            | "cointegrated/rubert-tiny2" | "Qwen/Qwen2.5-0.5B-Instruct" | ...  // Hugging Face id
            | "/abs/path/to/local/model",                         // своя модель (папка)
  "output_dir": "<run_dir>/model",   // сюда сохраняется модель + modelcraft.json
  "run_dir": "<run_dir>",
  "stop_file": "<run_dir>/STOP",
  "data": {
    "path": "/abs/path/file.csv | folder",
    "format": "csv" | "excel" | "jsonl" | "json" | "text" | "text_folder" | "image_folder",
    "delimiter": "," | ";" | "\t" | "|" | null,   // только для csv
    "encoding": "UTF-8" | "Windows-1251" | "UTF-16LE",
    "sheet": "",                                 // лист Excel, "" = первый
    "chat_layout": "messages" | "alpaca" | "columns" | "text" | null,
    "text_col": "", "label_col": "",             // text_classification
    "prompt_col": "", "response_col": "", "system_prompt": "",   // chat (layout=columns)
    "target_col": "", "problem": "Auto" | "Classification" | "Regression",
    "ignored_cols": [],                          // tabular
    "val_split": 0.15                            // доля данных на проверку
  },
  "train": {
    "preset": "Quick" | "Balanced" | "Max",
    "epochs": 3, "learning_rate": 0.0002, "batch_size": 4, "grad_accum": 2,
    "max_length": 1024,                          // токенов (тексты, чат)
    "lora_r": 16, "lora_alpha": 32, "use_4bit": false,   // chat
    "image_size": 224, "augment": true, "freeze_backbone": false,   // картинки
    "n_estimators": 300, "max_depth": 0,         // tabular (0 = авто); learning_rate тоже используется
    "device": "Auto" | "Cpu",
    "seed": 42,
    "customized": false
  }
}
```

### Форматы данных для чата
* `messages` — JSONL/JSON: `{"messages":[{"role":"system|user|assistant","content":"..."}]}`
  или ShareGPT `{"conversations":[{"from":"human|gpt|system","value":"..."}]}`.
* `alpaca` — столбцы `instruction`, необязательный `input`, `output`.
* `columns` — любая таблица; вопрос = `prompt_col`, ответ = `response_col`, общий `system_prompt`.
* `text` — `.txt`/`.md` файл (абзацы через пустую строку) или папка `text_folder` с такими файлами:
  дообучение «стилю» (продолжение текста).

### Картинки
Папка, внутри — по папке на категорию. Если внутри есть `train/` и `val|valid|validation|test/`,
используется готовое разделение. Расширения: jpg, jpeg, png, webp, bmp, gif, tif.

## 2. События (stdout)

| `type`     | Поля | Назначение |
|------------|------|------------|
| `log`      | `level` (`info`/`warn`/`sample`), `msg` | Сообщение. `sample` — пример ответа модели (показывается отдельной карточкой). |
| `stage`    | `stage` (`download`/`prepare`/`train`/`evaluate`/`save`/`load`/`export`), `msg` | Текущий этап. |
| `download` | `file`, `done`, `total` (байты) | Прогресс скачивания модели. |
| `progress` | `step`, `total`, `epoch?`, `loss?` (сглаженный train loss), `lr?`, `eta_s?` | Прогресс обучения. |
| `metric`   | `name`, `value`, `step?`, `epoch?` | Метрика на проверочных данных: `val_loss`, `val_accuracy`, `val_f1`, `val_r2`, `val_mae`, `val_perplexity`. |
| `done`     | `output_dir`, `metrics` {}, `stopped` | Обучение/экспорт завершены. |
| `error`    | `msg`, `code?`, `hint?`, `detail?`, `id?`, `package?` | Понятная ошибка. `code`: `oom`, `missing_package` (+`package`), `gated`, `not_found`, `network`, `data`, `generic`. |
| `env`      | `data` {python, packages{}, torch{version,cuda,rocm,mps,device,vram_gb}} | Ответ команды `env`. |
| `ready`    | `info` (= содержимое modelcraft.json) | `serve`: модель загружена. |
| `token`    | `id`, `text` | `serve`: потоковый кусочек ответа чата. |
| `result`   | `id`, `data` | `serve`: ответ на запрос. |

Ключи итоговых `done.metrics`: `accuracy`, `f1`, `baseline_accuracy` (угадывание самого частого класса),
`mae`, `rmse`, `r2`, `baseline_mae`, `val_loss`, `perplexity`, `train_examples`, `val_examples`, `epochs_done`.

## 3. `modelcraft.json` (в `output_dir`)

Общие поля: `format` (1), `task`, `model_id`, `created`, `metrics` {...}.

* **tabular**: `problem` (`classification`|`regression`), `target`, `classes` [..],
  `features` [{`name`, `kind`: `num`|`cat`, `default`, `min`?, `max`?, `choices`? [..]}],
  `importances` [{`name`, `value`}], `model_file`: `model.joblib`.
* **image_classification**: `arch`, `classes`, `image_size`, `mean`, `std`, `confusion` [[..]], `model_file`: `model.pt`.
* **text_classification**: `classes`, `max_length`, `confusion`; файлы модели Hugging Face в той же папке.
* **chat**: `base_model` (id), `base_model_path`, `adapter_dir` (`adapter`), `use_4bit`, `layout`,
  `system_prompt`, `max_length`, `samples` [{`prompt`, `answer`}].

## 4. `serve` — запросы (stdin)

```jsonc
{"id": 1, "op": "predict", "input": {"values": {"col": "value"}}}   // tabular
{"id": 2, "op": "predict", "input": {"path": "/abs/image.png"}}      // image
{"id": 3, "op": "predict", "input": {"text": "..."}}                 // text
// → {"type":"result","id":N,"data":{"prediction": "кошки" | 12.3,
//     "probabilities": [{"label":"кошки","p":0.93}, ...]}}            // по убыванию, top-10

{"id": 4, "op": "chat", "input": {"messages": [{"role":"user","content":"Привет"}],
  "temperature": 0.7, "max_new_tokens": 256, "use_adapter": true}}
// → {"type":"token","id":4,"text":"Здрав"} … → {"type":"result","id":4,"data":{"text":"..."}}
//   use_adapter=false — ответ исходной (не дообученной) модели, для сравнения.

{"id": 5, "op": "shutdown"}   // также воркер завершается при закрытии stdin
```

Ошибка в запросе → `{"type":"error","id":N,...}`, сервер продолжает работать.

## 5. `export --format`

| Задача | Формат | Результат |
|--------|--------|-----------|
| chat | `merged` | `<model>/merged/` — полная модель (safetensors) + токенизатор + `Modelfile` для Ollama + `README.txt` |
| text_classification, image_classification | `onnx` | `<model>/model.onnx` |
| tabular | `onnx` | `<model>/model.onnx` (нужен пакет `skl2onnx` → ошибка `missing_package`) |

По завершении — `{"type":"done","output_dir":"<путь к результату>","metrics":{},"stopped":false}`.

## 6. `fetch-dataset`

Скачивает набор с Hugging Face Hub (пакет `datasets`) и сохраняет его так, как ModelCraft читает
обычные файлы. События: `stage` (`download`, `convert`), `download` (`done`/`total` в байтах, а при
сохранении картинок — в штуках), `log`, затем
`{"type":"done","output_dir":"<файл или папка>","metrics":{"rows":N},"stopped":false}`.

| Что в наборе | Результат |
|--------------|-----------|
| картинки (`Image`) + класс (`ClassLabel` или столбец `label`…) | папка `<repo>-<split>/<класс>/000123.png` |
| чат: столбец `messages` / `conversations` (список или «словарь списков», роли `user`/`human`/`gpt`…) | `<repo>-<split>.jsonl` с `{"messages":[…]}` |
| остальное | `<repo>-<split>.csv`: только простые столбцы, `ClassLabel` → названия, `label` при наличии `label_text` убирается |

Если `--max-rows` меньше размера набора, берётся случайная выборка (`shuffle(seed=42)`).
Ошибки: `not_found`, `gated`, `network`, `data`, `missing_package` (`datasets`).

