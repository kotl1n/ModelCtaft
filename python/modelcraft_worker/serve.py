"""`serve` command: loads a trained model and answers requests read from stdin.

Every request is one JSON line (see docs/PROTOCOL.md §4):
``{"id": 1, "op": "predict" | "chat" | "shutdown", "input": {...}}``.
A failed request is answered with an ``error`` event carrying its ``id``; the
server keeps running. The process exits on ``shutdown`` or when stdin closes.
"""

import contextlib
import json
import os
import sys
import threading

from .common import ensure_hf_model, load_meta, pick_device
from .events import FriendlyError, emit, report_exception, stage, t

TOP_K = 10


def _ranked(probabilities, classes) -> list:
    pairs = sorted(zip(classes, (float(p) for p in probabilities)), key=lambda pair: -pair[1])
    return [{"label": str(label), "p": p} for label, p in pairs[:TOP_K]]


def _classified(probabilities, classes) -> dict:
    ranked = _ranked(probabilities, classes)
    return {"prediction": ranked[0]["label"], "probabilities": ranked}


# --------------------------------------------------------------------------- per-task models

class TabularModel:
    def __init__(self, model_dir: str, meta: dict):
        import joblib

        self.meta = meta
        self.pipe = joblib.load(os.path.join(model_dir, meta.get("model_file", "model.joblib")))

    def predict(self, request: dict) -> dict:
        import pandas as pd

        from .task_tabular import coerce_frame

        values = request.get("values") or {}
        features = self.meta["features"]
        # Form values arrive as text ("45,5", "" for empty); coerce_frame converts them like the training data.
        X = coerce_frame(pd.DataFrame([{f["name"]: values.get(f["name"]) for f in features}]), features)
        if self.meta["problem"] == "classification":
            return _classified(self.pipe.predict_proba(X)[0], self.pipe.classes_)
        return {"prediction": float(self.pipe.predict(X)[0])}


class ImageModel:
    def __init__(self, model_dir: str, meta: dict):
        import torch

        from .task_image import build_model, eval_transform

        self.meta, self.torch = meta, torch
        self.device = pick_device("Auto", quiet=True)
        self.model = build_model(meta["arch"], len(meta["classes"]), pretrained=False)
        state = torch.load(os.path.join(model_dir, meta.get("model_file", "model.pt")), map_location="cpu",
                           weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.transform = eval_transform(meta["image_size"], meta["mean"], meta["std"])

    def predict(self, request: dict) -> dict:
        from .task_image import load_rgb

        path = request.get("path") or ""
        if not os.path.isfile(path):
            raise FriendlyError(t(f"Картинка не найдена: {path}", f"Image not found: {path}"), code="data")
        try:
            image = load_rgb(path)
        except Exception as exc:
            raise FriendlyError(t("Не удалось открыть картинку — файл повреждён или это не изображение.",
                                  "Could not open the image — the file is damaged or not a picture."),
                                code="data") from exc
        x = self.transform(image).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            probabilities = self.model(x)[0].float().softmax(-1).cpu()
        return _classified(probabilities, self.meta["classes"])


class TextModel:
    def __init__(self, model_dir: str, meta: dict):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.meta, self.torch = meta, torch
        self.device = pick_device("Auto", quiet=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    def predict(self, request: dict) -> dict:
        text = str(request.get("text") or "").strip()
        if not text:
            raise FriendlyError(t("Введите текст.", "Enter some text."), code="data")
        enc = self.tokenizer(text, truncation=True, max_length=self.meta.get("max_length", 512), return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**enc.to(self.device)).logits
        return _classified(logits[0].float().softmax(-1).cpu(), self.meta["classes"])


class ChatModel:
    def __init__(self, model_dir: str, meta: dict):
        from peft import PeftModel
        from transformers import AutoTokenizer

        from .task_chat import ChatFormatter, choose_dtype, estimate_params_b, four_bit_available, load_base_model

        self.meta = meta
        base_path = meta.get("base_model_path") or ""
        if not os.path.isdir(base_path):  # cache moved or cleared: fetch the base model again
            base_path = ensure_hf_model(meta["base_model"])
        self.device = pick_device("Auto", quiet=True)
        four_bit = bool(meta.get("use_4bit")) and four_bit_available(self.device)
        base = load_base_model(base_path, self.device, choose_dtype(self.device, estimate_params_b(base_path)),
                               four_bit)
        adapter = os.path.join(model_dir, meta.get("adapter_dir", "adapter"))
        self.model = PeftModel.from_pretrained(base, adapter).eval()
        tokenizer = AutoTokenizer.from_pretrained(adapter)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.formatter = ChatFormatter(tokenizer)

    def _prompt(self, messages: list) -> str:
        from .task_chat import ROLES, _content

        messages = [{"role": ROLES.get(str(m.get("role", "")).lower(), "user"), "content": _content(m.get("content"))}
                    for m in messages if isinstance(m, dict)]
        if not messages:
            raise FriendlyError(t("Пустое сообщение.", "The message is empty."), code="data")
        if self.meta.get("layout") == "text":
            return messages[-1]["content"]  # a "style" model continues the text it is given
        system = self.meta.get("system_prompt") or ""
        if system and not any(m["role"] == "system" for m in messages):
            messages = [{"role": "system", "content": system}] + messages
        return self.formatter.render(messages, generation_prompt=True)

    def chat(self, request_id, request: dict) -> dict:
        from transformers import TextIteratorStreamer

        from .task_chat import generate

        text = self._prompt(request.get("messages") or [])
        temperature = max(0.0, float(request.get("temperature", 0.7)))
        max_new_tokens = min(4096, max(1, int(request.get("max_new_tokens", 256))))
        # use_adapter=false answers with the original model, to compare before/after training.
        adapter_off = self.model.disable_adapter() if request.get("use_adapter") is False else contextlib.nullcontext()
        streamer = TextIteratorStreamer(self.formatter.tok, skip_prompt=True, skip_special_tokens=True)
        failure = []

        def worker():
            try:
                with adapter_off:
                    generate(self.model, self.formatter, text, self.device, max_new_tokens, temperature, streamer)
            except BaseException as exc:  # forwarded to the main thread; unblock the streamer
                failure.append(exc)
                streamer.end()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        pieces = []
        for piece in streamer:
            if piece:
                pieces.append(piece)
                emit("token", id=request_id, text=piece)
        thread.join()
        if failure:
            raise failure[0]
        return {"text": "".join(pieces).strip()}


MODELS = {
    "tabular": TabularModel,
    "image_classification": ImageModel,
    "text_classification": TextModel,
    "chat": ChatModel,
}


# --------------------------------------------------------------------------- request loop

def run(model_dir: str) -> None:
    meta = load_meta(model_dir)
    stage("load", t("Загружаем модель…", "Loading the model…"))
    model = MODELS[meta["task"]](model_dir, meta)
    emit("ready", info=meta)

    for raw in iter(sys.stdin.buffer.readline, b""):
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            reply_id = request_id if request_id is not None else 0  # the UI always sends an id
            op = request.get("op")
            if op == "shutdown":
                break
            if op == "predict" and hasattr(model, "predict"):
                data = model.predict(request.get("input") or {})
            elif op == "chat" and hasattr(model, "chat"):
                data = model.chat(reply_id, request.get("input") or {})
            else:
                raise FriendlyError(t(f"Эта модель не поддерживает запрос «{op}».",
                                      f"This model does not support the “{op}” request."))
            emit("result", id=reply_id, data=data)
        except Exception as exc:  # one bad request must not stop the server
            report_exception(exc, request_id=request_id)
