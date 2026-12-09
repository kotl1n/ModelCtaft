"""Shared helpers: devices, data loading, model downloads, metadata."""

import contextlib
import fnmatch
import json
import math
import os
import random
import sys
import threading
import time

from .events import FriendlyError, StopRequested, emit, json_safe, log, stage, t

META_FILE = "modelcraft.json"


# --------------------------------------------------------------------------- devices

def pick_device(pref: str = "Auto", quiet: bool = False) -> str:
    """"cuda", "mps" or "cpu". ``quiet`` skips the "training on…" message (serve/export)."""
    import torch

    say = (lambda msg: None) if quiet else log
    if pref == "Cpu":
        say(t("Обучение на процессоре (выбрано в настройках).", "Training on the CPU (chosen in settings)."))
        return "cpu"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        say(t(f"Используется видеокарта: {name}", f"Using GPU: {name}"))
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        say(t("Используется видеокарта Apple (MPS).", "Using the Apple GPU (MPS)."))
        return "mps"
    say(t("Видеокарта не найдена — обучаем на процессоре.", "No GPU found — training on the CPU."))
    if not os.environ.get("OMP_NUM_THREADS"):  # an explicit user limit wins
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def dataloader_workers() -> int:
    # Worker processes are fragile with "spawn" (Windows/macOS) inside a GUI child process.
    if sys.platform.startswith("linux"):
        return min(4, max(0, (os.cpu_count() or 2) // 2))
    return 0


def mixed_precision(device: str):
    """Returns ``(autocast_factory, grad_scaler)``.

    CUDA trains in bfloat16 when the GPU supports it, otherwise in float16 with a
    GradScaler (protects small gradients from underflow). MPS and CPU use float32.
    """
    import torch

    if device != "cuda":
        return contextlib.nullcontext, None
    if torch.cuda.is_bf16_supported():
        return (lambda: torch.autocast("cuda", dtype=torch.bfloat16)), None
    return (lambda: torch.autocast("cuda", dtype=torch.float16)), torch.amp.GradScaler("cuda")


def backward(loss, scaler) -> None:
    (scaler.scale(loss) if scaler is not None else loss).backward()


def optimizer_step(optimizer, scheduler, scaler, params, clip: float = 1.0) -> None:
    """Gradient clipping + optimizer/scheduler step, with or without a GradScaler."""
    import torch

    if scaler is not None:
        scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(params, clip)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def warmup_schedule(optimizer, total_steps: int, warmup_frac: float = 0.06, kind: str = "cosine"):
    """Linear warm-up, then cosine (or linear) decay of the learning rate to zero."""
    import torch

    total = max(1, int(total_steps))
    warmup = int(total * warmup_frac)

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / (warmup + 1)
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        if kind == "linear":
            return 1.0 - progress
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def cpu_state(model) -> dict:
    """A detached CPU copy of the weights (used to remember the best epoch)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def hf_dtype_kwargs(dtype) -> dict:
    """transformers ≥ 4.56 calls this argument ``dtype``; older versions only know ``torch_dtype``."""
    import transformers
    from packaging.version import Version  # always installed together with transformers

    if Version(transformers.__version__).release >= (4, 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


# --------------------------------------------------------------------------- data

ENCODINGS = {"UTF-8": "utf-8-sig", "Windows-1251": "cp1251", "UTF-16LE": "utf-16"}


def read_table(data: dict):
    """Reads CSV / TSV / Excel / JSON / JSONL into a pandas DataFrame."""
    import pandas as pd

    path = data["path"]
    ext = os.path.splitext(path)[1].lower()
    if not os.path.exists(path):
        raise FriendlyError(t(f"Файл не найден: {path}", f"File not found: {path}"), code="data")
    if ext in (".xlsx", ".xlsm", ".xls", ".xlsb", ".ods"):
        sheet = data.get("sheet") or 0
        df = pd.read_excel(path, sheet_name=sheet)
    elif ext in (".jsonl", ".ndjson"):
        df = pd.read_json(path, lines=True, dtype=False)
    elif ext == ".json":
        with open(path, encoding="utf-8-sig") as fh:
            obj = json.load(fh)
        if isinstance(obj, dict):
            arrays = [v for v in obj.values() if isinstance(v, list)]
            obj = arrays[0] if arrays else [obj]
        df = pd.DataFrame(obj)
    else:
        encoding = ENCODINGS.get(data.get("encoding") or "UTF-8", "utf-8-sig")
        delimiter = data.get("delimiter") or None
        try:
            df = pd.read_csv(path, sep=delimiter, encoding=encoding, on_bad_lines="skip",
                             engine="python" if delimiter is None else "c", dtype=str, keep_default_na=False,
                             na_values=[""])
        except UnicodeDecodeError:
            df = pd.read_csv(path, sep=delimiter, encoding="cp1251", on_bad_lines="skip",
                             engine="python" if delimiter is None else "c", dtype=str, keep_default_na=False,
                             na_values=[""])
    df.columns = [str(c).strip() if str(c).strip() else f"column_{i + 1}" for i, c in enumerate(df.columns)]
    return df


def label_str(value) -> str:
    """Class label as text: 1.0 → "1" (Excel stores integers as floats), strips spaces."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def split_indices(n: int, val_frac: float, seed: int, labels=None):
    """Train/validation split, stratified by label (classes with a single example stay in train)."""
    idx = list(range(n))
    rng = random.Random(seed)
    val_frac = min(max(float(val_frac or 0.15), 0.05), 0.5)
    if labels is not None:
        by_class = {}
        for i, y in enumerate(labels):
            by_class.setdefault(y, []).append(i)
        train, val = [], []
        for items in by_class.values():
            rng.shuffle(items)
            k = min(len(items) - 1, max(1, round(len(items) * val_frac)))
            val.extend(items[:k])
            train.extend(items[k:])
        if val:
            rng.shuffle(train)
            rng.shuffle(val)
            return train, val
    rng.shuffle(idx)
    k = min(n - 1, max(1, round(n * val_frac)))
    return idx[k:], idx[:k]


# --------------------------------------------------------------------------- downloads

ALLOW = ["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja", "tokenizer*", "*vocab*", "*merges*"]
IGNORE = ["onnx/*", "openvino/*", "original/*", "coreml/*", "*.gguf", "*.onnx", "*.msgpack", "*.h5", "*.ot",
          "flax_model*", "tf_model*", "rust_model*", "*.pt", "*.pth", "training_args.bin", "*.md", ".gitattributes",
          "*.png", "*.jpg", "*.gif"]


def _matches(name: str, allow, ignore) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in allow) and not any(fnmatch.fnmatch(name, p) for p in ignore)


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _cached(repo_id: str) -> str:
    """Path of a model downloaded earlier; raises if it is missing or incomplete in the cache.

    The patterns must match the download ones: newer huggingface_hub versions
    otherwise report a partially downloaded repository as incomplete.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, local_files_only=True, allow_patterns=ALLOW + ["*.safetensors"],
                             ignore_patterns=IGNORE)


def ensure_hf_model(repo_id: str, stopper=None) -> str:
    """Downloads a Hugging Face model (with progress events) and returns its local path."""
    if os.path.isdir(repo_id):
        return repo_id
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub import constants

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    if offline:
        try:
            return _cached(repo_id)
        except Exception as exc:
            raise FriendlyError(
                t("Модель ещё не скачана, а включён офлайн-режим.", "The model is not downloaded yet and offline mode is on."),
                code="network",
                hint=t("Отключите офлайн-режим в Настройках для первой загрузки.", "Turn off offline mode in Settings for the first download."),
            ) from exc

    stage("download", t(f"Проверяем и скачиваем модель {repo_id}…", f"Checking and downloading model {repo_id}…"))
    try:
        info = HfApi().model_info(repo_id, files_metadata=True)
    except Exception as exc:
        # No connection: maybe it is already in the cache.
        try:
            path = _cached(repo_id)
            log(t("Нет связи — используем ранее скачанную модель.", "No connection — using the cached model."), "warn")
            return path
        except Exception:
            raise exc
    files = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    has_safetensors = any(f.endswith(".safetensors") for f in files)
    allow = ALLOW + ["*.safetensors" if has_safetensors else "*.bin"]
    total = sum(size for name, size in files.items() if _matches(name, allow, IGNORE))

    cache = os.path.join(constants.HF_HUB_CACHE, "models--" + repo_id.replace("/", "--"))
    result = {}

    def worker():
        try:
            result["path"] = snapshot_download(repo_id, allow_patterns=allow, ignore_patterns=IGNORE)
        except BaseException as exc:  # forwarded to the main thread
            result["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.5)
        done = _dir_size(os.path.join(cache, "blobs")) if os.path.isdir(cache) else 0
        emit("download", file=repo_id, done=min(done, total) if total else done, total=total)
        if stopper is not None and stopper.should_stop():
            raise StopRequested()
    if "error" in result:
        raise result["error"]
    emit("download", file=repo_id, done=total, total=total)
    return result["path"]


def download_url(url: str, dest: str, stopper=None) -> str:
    """Downloads a single file (e.g. torchvision weights) with progress events."""
    import urllib.request

    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    name = os.path.basename(dest)
    tmp = dest + ".part"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done, last = 0, 0.0
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    emit("download", file=name, done=done, total=total)
                if stopper is not None and stopper.should_stop():
                    raise StopRequested()
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    emit("download", file=name, done=done, total=max(total, done))
    return dest


# --------------------------------------------------------------------------- metadata

def save_meta(out_dir: str, meta: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    meta = dict(meta)
    meta.setdefault("created", time.strftime("%Y-%m-%d %H:%M:%S"))
    meta.setdefault("format", 1)
    with open(os.path.join(out_dir, META_FILE), "w", encoding="utf-8") as fh:
        json.dump(json_safe(meta), fh, ensure_ascii=False, indent=2, default=str)


def load_meta(model_dir: str) -> dict:
    path = os.path.join(model_dir, META_FILE)
    if not os.path.exists(path):
        raise FriendlyError(t("В папке нет обученной модели ModelCraft.", "This folder has no ModelCraft model."), code="data")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def evaluate_classifier(batches, n_classes: int) -> dict:
    """Validation loss, accuracy, macro F1 and confusion matrix from ``(logits, labels)`` batches.

    ``batches`` is usually a generator that runs the model; it is consumed under ``no_grad``.
    """
    import torch

    total_loss, y_true, y_pred = 0.0, [], []
    with torch.no_grad():
        for logits, labels in batches:
            total_loss += torch.nn.functional.cross_entropy(logits.float(), labels, reduction="sum").item()
            y_true += labels.tolist()
            y_pred += logits.argmax(-1).tolist()
    n = max(1, len(y_true))
    return {
        "loss": total_loss / n,
        "accuracy": sum(a == b for a, b in zip(y_true, y_pred)) / n,
        "f1": f1_macro(y_true, y_pred, n_classes),
        "confusion": confusion(y_true, y_pred, n_classes),
    }


def confusion(labels_true, labels_pred, n_classes: int):
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for a, b in zip(labels_true, labels_pred):
        matrix[int(a)][int(b)] += 1
    return matrix


def f1_macro(labels_true, labels_pred, n_classes: int) -> float:
    scores = []
    for c in range(n_classes):
        tp = sum(1 for a, b in zip(labels_true, labels_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(labels_true, labels_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(labels_true, labels_pred) if a == c and b != c)
        if tp + fp + fn == 0:
            continue
        scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0
