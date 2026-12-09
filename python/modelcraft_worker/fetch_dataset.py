"""`fetch-dataset` command: downloads a dataset from the Hugging Face Hub and saves it
as ordinary files that the ModelCraft data step already understands:

* tables / texts      → CSV (class numbers are replaced by class names);
* chat conversations  → JSONL with a ``messages`` list per line;
* images with labels  → a folder with one sub-folder per class.

The UI then reads the result exactly like a file the user picked by hand.
"""

import csv
import json
import os
import re
import threading

from .events import FriendlyError, StopRequested, emit, log, stage, t

IMAGE_EXT = ".png"
# Old datasets with a loading script are not supported by `datasets` 4+, but the Hub
# keeps an automatic Parquet copy of most of them in this branch.
PARQUET_REVISION = "refs/convert/parquet"
LABEL_NAMES = ("label", "labels", "class", "category", "target", "sentiment", "fine_label", "coarse_label")
CHAT_COLUMNS = ("messages", "conversations", "conversation", "dialog", "dialogue", "chat")
ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
            "model": "assistant", "system": "system"}


def run(repo: str, out_dir: str, task: str, config: str = "", split: str = "", max_rows: int = 0, stopper=None):
    repo = repo.strip().strip("/")
    repo = re.sub(r"^https?://huggingface\.co/datasets/", "", repo)
    if not repo:
        raise FriendlyError(t("Укажите название набора данных.", "Enter a dataset name."), code="data")
    os.makedirs(out_dir, exist_ok=True)

    import datasets  # noqa: F401 — fails early with a missing_package error if absent

    revision = None
    try:
        config = config.strip() or _pick_config(repo, revision)
    except _ScriptDataset:
        revision = PARQUET_REVISION
        log(t("Набор устроен по-старому — берём его автоматическую копию в формате Parquet.",
              "This is an old-style dataset — using its automatic Parquet copy."))
        config = config.strip() or _pick_config(repo, revision)
    split = split.strip() or _pick_split(repo, config, revision)
    stage("download", t(f"Скачиваем набор {repo} ({split})…", f"Downloading dataset {repo} ({split})…"))
    ds = _load(repo, config, split, revision, stopper)

    total = len(ds)
    if max_rows and total > max_rows:
        # Many datasets are sorted by class: take a random part, not the first rows.
        ds = ds.shuffle(seed=42).select(range(max_rows))
        log(t(f"Примеров в наборе: {total}. Берём случайные {max_rows}.",
              f"The dataset has {total} examples — taking a random {max_rows}."))
    stage("convert", t("Сохраняем в понятном формате…", "Saving in a readable format…"))

    base = re.sub(r"[^\w.-]+", "_", repo.replace("/", "__"))
    if config and config != "default":
        base += "-" + re.sub(r"[^\w.-]+", "_", config)
    base += "-" + re.sub(r"[^\w.-]+", "_", split)

    image_col = _image_column(ds)
    if task == "image_classification" or (image_col and task not in ("chat",)):
        if not image_col:
            raise FriendlyError(
                t("В этом наборе нет картинок.", "This dataset has no images."),
                code="data",
                hint=t("Для распознавания картинок нужен набор с изображениями и классами.",
                       "Image classification needs a dataset with pictures and classes."),
            )
        path, rows = _save_images(ds, image_col, os.path.join(out_dir, base), stopper)
    elif task == "chat" and _chat_column(ds):
        path, rows = _save_chat(ds, _chat_column(ds), os.path.join(out_dir, base + ".jsonl"))
    else:
        path, rows = _save_table(ds, os.path.join(out_dir, base + ".csv"))
    log(t(f"Готово, сохранено примеров: {rows}.", f"Done: {rows} examples saved."))
    emit("done", output_dir=path, metrics={"rows": rows}, stopped=False)


# ---------------------------------------------------------------- choosing what to load

class _ScriptDataset(Exception):
    pass


def _is_script_error(exc: BaseException) -> bool:
    return "scripts are no longer supported" in str(exc).lower()


def _pick_config(repo: str, revision=None) -> str:
    from datasets import get_dataset_config_names

    try:
        names = get_dataset_config_names(repo, revision=revision)
    except Exception as exc:  # noqa: BLE001
        if revision is None and _is_script_error(exc):
            raise _ScriptDataset() from exc
        raise _friendly(exc, repo) from exc
    if not names:
        return ""
    choice = "default" if "default" in names else names[0]
    if len(names) > 1:
        others = ", ".join(n for n in names[:8] if n != choice)
        log(t(f"У набора несколько вариантов, берём «{choice}». Другие: {others}",
              f"The dataset has several subsets, using “{choice}”. Others: {others}"))
    return choice


def _pick_split(repo: str, config: str, revision=None) -> str:
    from datasets import get_dataset_split_names

    try:
        names = get_dataset_split_names(repo, config or None, revision=revision)
    except Exception as exc:  # noqa: BLE001
        raise _friendly(exc, repo) from exc
    for wanted in ("train", "training"):
        if wanted in names:
            return wanted
    return names[0] if names else "train"


def _load(repo: str, config: str, split: str, revision, stopper):
    """load_dataset in a thread, so the download can show progress and be stopped."""
    from datasets import load_dataset
    from huggingface_hub import HfApi, constants

    total = 0
    try:
        info = HfApi().dataset_info(repo, files_metadata=True)
        total = sum((s.size or 0) for s in (info.siblings or []) if s.rfilename.endswith(
            (".parquet", ".csv", ".json", ".jsonl", ".arrow", ".tsv", ".txt", ".zip", ".gz", ".tar")))
    except Exception:  # noqa: BLE001 — progress is optional
        pass
    cache = os.path.join(constants.HF_HUB_CACHE, "datasets--" + repo.replace("/", "--"), "blobs")
    result = {}

    def worker():
        try:
            result["ds"] = load_dataset(repo, config or None, split=split, revision=revision)
        except BaseException as exc:  # forwarded to the main thread
            result["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.5)
        if total:
            done = _dir_size(cache)
            emit("download", file=repo, done=min(done, total), total=total)
        if stopper is not None and stopper.should_stop():
            raise StopRequested()
    if "error" in result:
        raise _friendly(result["error"], repo) from result["error"]
    return result["ds"]


def _dir_size(path: str) -> int:
    size = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                size += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return size


def _friendly(exc: BaseException, repo: str) -> BaseException:
    text = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(exc, FriendlyError):
        return exc
    if "gated" in text or "must be authenticated" in text or "401" in text:
        return FriendlyError(
            t("Этот набор данных требует разрешения автора.", "This dataset requires the author's permission."),
            code="gated",
            hint=t("Откройте страницу набора на huggingface.co, примите условия и вставьте токен в Настройках.",
                   "Open the dataset page on huggingface.co, accept its terms and paste your token in Settings."),
        )
    if "notfound" in text or "doesn't exist" in text or "404" in text:
        return FriendlyError(
            t(f"Набор «{repo}» не найден на Hugging Face.", f"Dataset “{repo}” was not found on Hugging Face."),
            code="not_found",
            hint=t("Проверьте название (вида «автор/набор») — его можно скопировать со страницы набора.",
                   "Check the name (like “author/dataset”) — copy it from the dataset page."),
        )
    if _is_script_error(exc):
        return FriendlyError(
            t("Этот набор устроен по-старому (со скриптом загрузки) и не поддерживается.",
              "This dataset uses an old loading script and is not supported."),
            code="data",
            hint=t("Поищите на huggingface.co другую версию этого набора — в формате Parquet или CSV.",
                   "Look for another copy of this dataset on huggingface.co — in Parquet or CSV format."),
        )
    if "split" in text and ("unknown" in text or "should be one of" in text):
        return FriendlyError(t("В наборе нет такой части (split).", "The dataset has no such split."), code="data",
                             hint=str(exc)[:300])
    if any(s in text for s in ("connection", "timed out", "max retries", "name resolution", "offline")):
        return FriendlyError(
            t("Не удалось скачать набор — нет связи с сервером.", "Could not download the dataset — no connection."),
            code="network",
            hint=t("Проверьте интернет. Если huggingface.co недоступен, укажите зеркало в Настройках.",
                   "Check your internet connection. If huggingface.co is blocked, set a mirror in Settings."),
        )
    return exc


# ---------------------------------------------------------------- recognising columns

def _image_column(ds):
    from datasets import Image

    for name, feature in ds.features.items():
        if isinstance(feature, Image):
            return name
    return None


def _label_column(ds, exclude=()):
    from datasets import ClassLabel

    for name, feature in ds.features.items():
        if name not in exclude and isinstance(feature, ClassLabel):
            return name
    for wanted in LABEL_NAMES:
        for name in ds.features:
            if name.lower() == wanted and name not in exclude:
                return name
    return None


def _turns(value):
    """Conversation turns as a list of dicts: datasets stores them either as a list of
    dicts or column-wise, as a dict of lists ({"role": [...], "content": [...]})."""
    if isinstance(value, dict):
        keys = list(value)
        length = max((len(v) for v in value.values() if isinstance(v, list)), default=0)
        return [{k: (value[k][i] if isinstance(value[k], list) and i < len(value[k]) else None) for k in keys}
                for i in range(length)]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)]
    return []


def _chat_column(ds):
    if len(ds) == 0:
        return None
    first = ds[0]
    for name in ds.features:
        if name.lower() not in CHAT_COLUMNS:
            continue
        turns = _turns(first[name])
        if turns and any(k in turns[0] for k in ("content", "value", "text")):
            return name
    return None


def _scalar(feature) -> bool:
    from datasets import ClassLabel, Value

    return isinstance(feature, (Value, ClassLabel))


def _cell(value, feature):
    from datasets import ClassLabel

    if isinstance(feature, ClassLabel) and isinstance(value, int) and 0 <= value < feature.num_classes:
        return feature.int2str(value)
    if value is None:
        return ""
    return value


# ---------------------------------------------------------------- writers

def _save_table(ds, path: str):
    columns = [n for n, f in ds.features.items() if _scalar(f)]
    dropped = [n for n in ds.features if n not in columns]
    # "label" (a number) next to "label_text" (its name): keep only the readable one.
    columns = [c for c in columns if not any(f"{c}{suffix}" in columns for suffix in ("_text", "_name", "_str"))]
    if not columns:
        raise FriendlyError(
            t("В наборе нет столбцов с текстом или числами.", "The dataset has no text or number columns."),
            code="data",
        )
    if dropped:
        log(t(f"Пропускаем сложные столбцы: {', '.join(dropped)}", f"Skipping complex columns: {', '.join(dropped)}"))
    rows = 0
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for batch in ds.select_columns(columns).iter(batch_size=1000):
            for i in range(len(batch[columns[0]])):
                writer.writerow([_cell(batch[c][i], ds.features[c]) for c in columns])
                rows += 1
    return path, rows


def _save_chat(ds, column: str, path: str):
    rows = 0
    with open(path, "w", encoding="utf-8") as fh:
        for item in ds:
            messages = []
            for turn in _turns(item[column]):
                role = ROLE_MAP.get(str(turn.get("role") or turn.get("from") or "").lower())
                content = turn.get("content") or turn.get("value") or turn.get("text") or ""
                if role and str(content).strip():
                    messages.append({"role": role, "content": str(content)})
            if any(m["role"] == "assistant" for m in messages):
                fh.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                rows += 1
    if not rows:
        raise FriendlyError(t("Не нашли в наборе диалогов.", "No conversations were found in the dataset."), code="data")
    return path, rows


def _save_images(ds, image_col: str, folder: str, stopper):
    label_col = _label_column(ds, exclude=(image_col,))
    if not label_col:
        raise FriendlyError(
            t("У картинок в этом наборе нет классов.", "The pictures in this dataset have no classes."),
            code="data",
            hint=t("Нужен набор, где у каждой картинки есть метка (столбец label).",
                   "You need a dataset where every picture has a label (a “label” column)."),
        )
    feature = ds.features[label_col]
    os.makedirs(folder, exist_ok=True)
    total = len(ds)
    rows = 0
    for i, item in enumerate(ds):
        name = _safe_dir(str(_cell(item[label_col], feature)))
        class_dir = os.path.join(folder, name)
        os.makedirs(class_dir, exist_ok=True)
        image = item[image_col]
        if image is None:
            continue
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        image.save(os.path.join(class_dir, f"{i:06d}{IMAGE_EXT}"))
        rows += 1
        if i % 50 == 0:
            emit("download", file=t("картинки", "pictures"), done=i, total=total)
            if stopper is not None and stopper.should_stop():
                raise StopRequested()
    return folder, rows


def _safe_dir(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return name or "_"
