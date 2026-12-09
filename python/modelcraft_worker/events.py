"""JSON-lines events sent to the ModelCraft UI, plus friendly error handling."""

import json
import math
import os
import re
import sys
import time
import traceback

LANG = os.environ.get("MODELCRAFT_LANG", "en")

# Real stdout is reserved for JSON events. Everything libraries print goes to
# stderr, which the UI shows in the log panel.
_OUT = sys.stdout
sys.stdout = sys.stderr


def t(ru: str, en: str) -> str:
    return ru if LANG == "ru" else en


def emit(kind: str, **fields) -> None:
    fields["type"] = kind
    _OUT.write(json.dumps(json_safe(fields), ensure_ascii=False, default=_json_default) + "\n")
    _OUT.flush()


def json_safe(value):
    """NaN/inf are not valid JSON (the UI's parser rejects them): send null instead."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def _json_default(value):
    try:
        import numpy as np  # noqa: WPS433

        if isinstance(value, np.generic):
            return json_safe(value.item())
        if isinstance(value, np.ndarray):
            return json_safe(value.tolist())
    except ImportError:
        pass
    return str(value)


def log(msg: str, level: str = "info") -> None:
    emit("log", level=level, msg=msg)


def stage(name: str, msg: str) -> None:
    emit("stage", stage=name, msg=msg)


def metric(name: str, value: float, step=None, epoch=None) -> None:
    if value is None:
        return
    value = float(value)
    if value != value:  # NaN
        return
    emit("metric", name=name, value=value, step=step, epoch=epoch)


def done(output_dir, metrics=None, stopped: bool = False) -> None:
    """Final event. The UI reads `metrics` as name → number, so only finite numbers are sent."""
    clean = {}
    for name, value in (metrics or {}).items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            clean[name] = value
    emit("done", output_dir=str(output_dir), metrics=clean, stopped=bool(stopped))


class FriendlyError(Exception):
    """An error with a message a beginner understands and an optional hint."""

    def __init__(self, msg: str, code: str = "generic", hint: str = None, package: str = None):
        super().__init__(msg)
        self.msg = msg
        self.code = code
        self.hint = hint
        self.package = package


class StopRequested(Exception):
    pass


class Stopper:
    """Polls the STOP file written by the UI (portable alternative to signals)."""

    def __init__(self, path):
        self.path = path
        self._last = 0.0
        self._stopped = False

    def should_stop(self) -> bool:
        if self._stopped:
            return True
        now = time.monotonic()
        if self.path and now - self._last > 0.5:
            self._last = now
            self._stopped = os.path.exists(self.path)
        return self._stopped


class Progress:
    """Throttled progress events with a smoothed loss and ETA."""

    def __init__(self, total: int):
        self.total = max(int(total), 1)
        self.start = time.monotonic()
        self._last_emit = 0.0
        self.loss_ema = None

    def update(self, step: int, loss=None, epoch=None, lr=None, force=False):
        if loss is not None and loss == loss:
            self.loss_ema = loss if self.loss_ema is None else 0.9 * self.loss_ema + 0.1 * loss
        now = time.monotonic()
        if not force and now - self._last_emit < 0.3 and step < self.total:
            return
        self._last_emit = now
        elapsed = now - self.start
        eta = elapsed / step * (self.total - step) if step > 0 else None
        emit(
            "progress",
            step=int(step),
            total=self.total,
            epoch=epoch,
            loss=self.loss_ema,
            lr=lr,
            eta_s=eta,
        )


PACKAGE_NAMES = {
    "sklearn": "scikit-learn",
    "PIL": "pillow",
    "yaml": "pyyaml",
    "skl2onnx": "skl2onnx",
    "onnx": "onnx",
    "bitsandbytes": "bitsandbytes",
    "peft": "peft",
    "transformers": "transformers",
    "torchvision": "torchvision",
    "torch": "torch",
    "openpyxl": "openpyxl",
    "xlrd": "xlrd",
    "odf": "odfpy",
    "pyxlsb": "pyxlsb",
    "onnxscript": "onnxscript",
    "sentencepiece": "sentencepiece",
    "google": "protobuf",
    "accelerate": "accelerate",
    "safetensors": "safetensors",
    "tokenizers": "tokenizers",
    "huggingface_hub": "huggingface_hub",
    "datasets": "datasets",
    "pyarrow": "pyarrow",
}

# transformers / peft report missing optional dependencies as ImportError("… pip install X …").
_PIP_HINT = re.compile(r"pip install [\"'`]?([A-Za-z][A-Za-z0-9_.\-]*)")


def _missing_package(exc: BaseException):
    """Name of the pip package whose absence caused ``exc`` (also when a library wrapped the ImportError)."""
    for _ in range(5):
        if exc is None:
            return None
        if isinstance(exc, ModuleNotFoundError) and exc.name:
            module = exc.name.split(".")[0]
            return PACKAGE_NAMES.get(module, module)
        if isinstance(exc, ImportError) and _PIP_HINT.search(str(exc)):
            return _PIP_HINT.search(str(exc)).group(1)
        exc = exc.__cause__
    return None


def report_exception(exc: BaseException, request_id=None) -> None:
    detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    msg, code, hint, package = str(exc), "generic", None, None
    text = f"{type(exc).__name__}: {exc}".lower()

    missing = None if isinstance(exc, FriendlyError) else _missing_package(exc)

    if isinstance(exc, FriendlyError):
        msg, code, hint, package = exc.msg, exc.code, exc.hint, exc.package
    elif missing:
        package, code = missing, "missing_package"
        msg = t(f"Не установлен пакет «{package}».", f"Package “{package}” is not installed.")
        hint = t("Нажмите «Установить», и ModelCraft докачает его.", "Click “Install” and ModelCraft will fetch it.")
    elif isinstance(exc, MemoryError) or "can't allocate memory" in text:
        code = "oom"
        msg = t("Не хватило оперативной памяти.", "The computer ran out of memory (RAM).")
        hint = t(
            "Закройте другие программы, уменьшите размер пакета и длину текста или выберите модель поменьше.",
            "Close other programs, reduce the batch size and text length or pick a smaller model.",
        )
    elif "out of memory" in text or "outofmemory" in text or "mps backend out of memory" in text:
        code = "oom"
        msg = t("Не хватило памяти видеокарты.", "The GPU ran out of memory.")
        hint = t(
            "Уменьшите размер пакета и длину текста, включите сжатие 4-bit или выберите модель поменьше. "
            "Кнопка «Исправить автоматически» сделает это за вас.",
            "Reduce the batch size and text length, enable 4-bit compression or pick a smaller model. "
            "“Fix automatically” will do it for you.",
        )
    elif "gatedrepo" in text or "gated repo" in text or "access to model" in text:
        code = "gated"
        msg = t("Эта модель требует разрешения автора.", "This model requires the author's permission.")
        hint = t(
            "Откройте страницу модели на huggingface.co, примите условия и вставьте токен в Настройках.",
            "Open the model page on huggingface.co, accept its terms and paste your token in Settings.",
        )
    elif "repositorynotfound" in text or "404 client error" in text:
        code = "not_found"
        msg = t("Модель не найдена на Hugging Face.", "Model not found on Hugging Face.")
        hint = t("Проверьте название модели (вида «автор/модель»).", "Check the model name (like “author/model”).")
    elif any(s in text for s in ("connection", "timed out", "max retries", "name resolution", "offline", "localentrynotfound")):
        code = "network"
        msg = t("Не удалось скачать модель — нет связи с сервером.", "Could not download the model — no connection.")
        hint = t(
            "Проверьте интернет. Если huggingface.co недоступен, укажите зеркало в Настройках.",
            "Check your internet connection. If huggingface.co is blocked, set a mirror in Settings.",
        )
    elif isinstance(exc, (UnicodeDecodeError,)):
        code = "data"
        msg = t("Не удалось прочитать файл: неизвестная кодировка.", "Could not read the file: unknown encoding.")
        hint = t("Сохраните файл в кодировке UTF-8.", "Save the file as UTF-8.")
    emit("error", msg=msg, code=code, hint=hint, detail=detail, id=request_id, package=package)
