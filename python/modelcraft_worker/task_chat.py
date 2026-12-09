"""Chat / instruction tuning of causal language models with LoRA (peft).

Only small "adapter" matrices are trained; the base model stays frozen. The
adapter and tokenizer are saved to ``<output_dir>/adapter`` after every epoch,
so stopping (or a crash) still leaves a usable model.

Layouts (``data.chat_layout``):
* ``messages`` — ``{"messages": [{"role", "content"}]}`` or ShareGPT ``{"conversations": [{"from", "value"}]}``;
* ``alpaca``   — columns ``instruction``, optional ``input``, ``output``;
* ``columns``  — any table: ``prompt_col`` → ``response_col``;
* ``text``     — a .txt/.md file or folder: the model learns to continue text in that style.

Chat examples are trained on the assistant's answers only (``ChatFormatter``).
``serve`` and ``export`` reuse the loading and generation helpers defined here.
"""

import json
import math
import os
import re

import torch

from .common import (ENCODINGS, backward, ensure_hf_model, hf_dtype_kwargs, mixed_precision, optimizer_step,
                     pick_device, read_table, save_meta, set_seed, split_indices, warmup_schedule)
from .events import FriendlyError, Progress, StopRequested, done, log, metric, stage, t

ADAPTER_DIR = "adapter"
MAX_VAL_EXAMPLES = 200
EVALS_PER_EPOCH = 3
SAMPLE_COUNT = 3
SAMPLE_TOKENS = 128
TEXT_PROMPT_TOKENS = 24     # "text" layout samples: continue the first tokens of a held-out passage
IGNORE = -100               # label value the loss skips

# Used when a model has no chat template of its own (base, non-instruct models).
GENERIC_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}{{ m['content'] }}\n\n"
    "{% elif m['role'] == 'user' %}### User:\n{{ m['content'] }}\n\n"
    "{% else %}### Assistant:\n{{ m['content'] }}{{ eos_token }}\n\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}### Assistant:\n{% endif %}"
)
ROLES = {"system": "system", "user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant",
         "bot": "assistant", "model": "assistant", "chatgpt": "assistant"}
TEXT_EXT = (".txt", ".md")


# --------------------------------------------------------------------------- data

def _content(value) -> str:
    """Message text; OpenAI-style lists of parts are joined."""
    if isinstance(value, list):
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _conversation(raw) -> list:
    """Normalises one conversation; returns [] if there is nothing to learn from."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    messages = []
    for m in raw if isinstance(raw, list) else []:
        if not isinstance(m, dict):
            continue
        role = ROLES.get(str(m.get("role", m.get("from", ""))).strip().lower())
        text = _content(m.get("content", m.get("value"))).strip()
        if role and text:
            messages.append({"role": role, "content": text})
    while messages and messages[-1]["role"] != "assistant":
        messages.pop()
    roles = {m["role"] for m in messages}
    return messages if {"user", "assistant"} <= roles else []


def _column(df, *names):
    lower = {str(c).strip().lower(): c for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


def _read_documents(data: dict) -> list:
    path = data["path"]
    if os.path.isdir(path):
        files = sorted(os.path.join(root, n) for root, _, names in os.walk(path)
                       for n in names if n.lower().endswith(TEXT_EXT) and not n.startswith("."))
    elif os.path.exists(path):
        files = [path]
    else:
        raise FriendlyError(t(f"Файл не найден: {path}", f"File not found: {path}"), code="data")
    encoding = ENCODINGS.get(data.get("encoding") or "UTF-8", "utf-8-sig")
    documents = []
    for name in files:
        try:
            with open(name, encoding=encoding) as fh:
                documents.append(fh.read())
        except UnicodeDecodeError:
            with open(name, encoding="cp1251", errors="replace") as fh:
                documents.append(fh.read())
    return [d for d in documents if d.strip()]


def guess_layout(data: dict) -> str:
    if data.get("chat_layout"):
        return data["chat_layout"]
    if data.get("format") in ("text", "text_folder") or os.path.isdir(data["path"]) \
            or data["path"].lower().endswith(TEXT_EXT):
        return "text"
    if data.get("prompt_col") and data.get("response_col"):
        return "columns"
    return "messages"


def load_conversations(data: dict, layout: str) -> list:
    df = read_table(data)
    system = (data.get("system_prompt") or "").strip()
    conversations = []
    if layout == "messages":
        cols = [c for c in (_column(df, name) for name in ("messages", "conversations", "conversation")) if c]
        if not cols:
            raise FriendlyError(t("В файле нет поля «messages» или «conversations».",
                                  "The file has no “messages” or “conversations” field."), code="data")
        # Each record may use either field (OpenAI "messages" or ShareGPT "conversations").
        for i in range(len(df)):
            values = [df[c].iloc[i] for c in cols]
            conversations.append(_conversation(next((v for v in values if isinstance(v, (list, str))), None)))
    elif layout in ("alpaca", "columns"):
        if layout == "alpaca":
            prompt, extra, answer = _column(df, "instruction"), _column(df, "input"), _column(df, "output", "response")
        else:
            prompt, extra, answer = data.get("prompt_col"), None, data.get("response_col")
        if prompt not in df.columns or answer not in df.columns:
            raise FriendlyError(
                t("Не выбраны колонки с вопросом и ответом.", "The question and answer columns are not chosen."),
                code="data", hint=t("Укажите их на шаге «Данные».", "Choose them on the “Data” step."))
        for i in range(len(df)):
            question = _content(df[prompt].iloc[i]).strip()
            if extra is not None and _content(df[extra].iloc[i]).strip():
                question += "\n\n" + _content(df[extra].iloc[i]).strip()
            conversations.append(_conversation([{"role": "user", "content": question},
                                                {"role": "assistant", "content": _content(df[answer].iloc[i])}]))
    else:
        raise FriendlyError(t(f"Неизвестный формат диалогов: {layout}", f"Unknown chat layout: {layout}"), code="data")
    good = [c for c in conversations if c]
    if len(good) < len(conversations):
        log(t(f"Пропущено примеров без вопроса или ответа: {len(conversations) - len(good)}.",
              f"Skipped examples without a question or an answer: {len(conversations) - len(good)}."))
    if system:
        good = [c if c[0]["role"] == "system" else [{"role": "system", "content": system}] + c for c in good]
    return good


# --------------------------------------------------------------------------- tokenization

class ChatFormatter:
    """Renders conversations with the model's chat template and marks the tokens to learn."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.system_ok = self._supports_system()

    def _supports_system(self) -> bool:
        probe = [{"role": "system", "content": "SYSTEM-PROBE"}, {"role": "user", "content": "hi"}]
        try:
            return "SYSTEM-PROBE" in self._apply(probe, False)
        except Exception:  # some templates (e.g. Gemma) reject the system role
            return False

    def _apply(self, messages, generation_prompt: bool) -> str:
        # enable_thinking=False keeps Qwen3-style models from "thinking aloud"; other templates ignore it.
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt,
                                            enable_thinking=False)

    def render(self, messages, generation_prompt: bool = False) -> str:
        if not self.system_ok and messages and messages[0]["role"] == "system":
            system, messages = messages[0]["content"], [dict(m) for m in messages[1:]]
            if messages and messages[0]["role"] == "user":
                messages[0]["content"] = system + "\n\n" + messages[0]["content"]
        return self._apply(messages, generation_prompt)

    def ids(self, text: str, **kwargs):
        """Tokenizes rendered text; no second BOS if the template already wrote one."""
        bos = self.tok.bos_token
        return self.tok(text, add_special_tokens=not (bos and text.startswith(bos)), **kwargs)

    def _spans(self, messages, full: str, last_only: bool):
        """Character ranges of assistant answers, or None if the template is not prefix-consistent."""
        turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        spans = []
        for i in turns[-1:] if last_only else turns:
            prompt = self.render(messages[:i], generation_prompt=True)    # … up to where the answer starts
            upto = full if i == turns[-1] else self.render(messages[:i + 1])  # … including the answer
            if not (full.startswith(upto) and upto.startswith(prompt) and len(upto) > len(prompt)):
                return None
            spans.append((len(prompt), len(upto)))
        return spans

    def encode(self, messages):
        """Returns (input_ids, labels) where only assistant answers are learned.

        Falls back to the last answer only, then to the whole text, when a
        template renders earlier turns differently (e.g. Qwen3 thinking blocks).
        """
        full = self.render(messages)
        spans = self._spans(messages, full, last_only=False) or self._spans(messages, full, last_only=True)
        if spans is None:
            ids = self.ids(full)["input_ids"]
            return ids, list(ids)
        if self.tok.is_fast:
            enc = self.ids(full, return_offsets_mapping=True)
            ids = enc["input_ids"]
            labels = [tok if end > start and any(a <= start < b for a, b in spans) else IGNORE
                      for tok, (start, end) in zip(ids, enc["offset_mapping"])]
        else:  # slow tokenizers have no offsets: locate the answers by token counts of the prefixes
            ids = self.ids(full)["input_ids"]
            labels = [IGNORE] * len(ids)
            for a, b in spans:
                lo, hi = len(self.ids(full[:a])["input_ids"]), len(self.ids(full[:b])["input_ids"])
                labels[lo:hi] = ids[lo:hi]
        return ids, labels


def encode_text_blocks(tokenizer, documents: list, max_length: int) -> list:
    """Packs paragraphs into blocks of up to ``max_length`` tokens (all tokens are learned)."""
    paragraphs = [p.strip() for doc in documents for p in re.split(r"\n\s*\n", doc) if p.strip()]
    blocks, current = [], []
    for ids in tokenizer([p + "\n\n" for p in paragraphs], add_special_tokens=False)["input_ids"]:
        while ids:
            room = max_length - len(current)
            if len(ids) <= room:
                current, ids = current + ids, []
            elif current:
                blocks.append(current)
                current = []
            else:  # a paragraph longer than a whole block
                blocks.append(ids[:max_length])
                ids = ids[max_length:]
    if current:
        blocks.append(current)
    return [(b, list(b)) for b in blocks if len(b) >= 8]


def _collate(pad_id: int):
    def collate(batch):
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, (ids, lab) in enumerate(batch):
            input_ids[row, :len(ids)] = torch.tensor(ids)
            labels[row, :len(lab)] = torch.tensor(lab)
            mask[row, :len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    return collate


# --------------------------------------------------------------------------- model loading (shared with serve/export)

def checkpoint_dtype(path: str) -> str:
    """The dtype the weights were published in ("bfloat16", "float32"…), from config.json."""
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as fh:
            config = json.load(fh)
    except (OSError, ValueError):
        return ""
    return str(config.get("torch_dtype") or config.get("dtype") or "")


def estimate_params_b(path: str) -> float:
    """Parameter count in billions, estimated from the weight files (before loading anything)."""
    files = [os.path.join(path, f) for f in os.listdir(path)]
    weights = [f for f in files if f.endswith(".safetensors")] or [f for f in files if f.endswith(".bin")]
    bytes_per_param = 4 if checkpoint_dtype(path) == "float32" else 2
    return sum(os.path.getsize(f) for f in weights) / bytes_per_param / 1e9


def choose_dtype(device: str, params_b: float):
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.float32 if params_b <= 1 else torch.float16
    return torch.float32


def four_bit_available(device: str) -> bool:
    if device != "cuda":
        return False
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        return False
    return True


def load_base_model(path: str, device: str, dtype, four_bit: bool):
    from transformers import AutoModelForCausalLM

    kwargs = hf_dtype_kwargs(dtype)
    if four_bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    return model if four_bit else model.to(device)


def generate(model, formatter: ChatFormatter, text: str, device: str, max_new_tokens: int = SAMPLE_TOKENS,
             temperature: float = 0.0, streamer=None) -> str:
    """Generates a continuation of ``text`` (already rendered with the chat template, if any)."""
    enc = formatter.ids(text, return_tensors="pt")
    prompt_ids = enc["input_ids"].to(device)
    kwargs = dict(input_ids=prompt_ids, attention_mask=enc["attention_mask"].to(device), streamer=streamer,
                  max_new_tokens=max_new_tokens, repetition_penalty=1.1, pad_token_id=formatter.tok.pad_token_id)
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        out = model.generate(**kwargs)
    return formatter.tok.decode(out[0, prompt_ids.shape[1]:], skip_special_tokens=True).strip()


# --------------------------------------------------------------------------- training

def _val_loss(model, loader, device, autocast) -> float:
    """Average loss per learned token on the validation examples."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast():
                loss = model(**batch).loss
            n = int((batch["labels"][:, 1:] != IGNORE).sum())
            total += float(loss) * n
            count += n
    model.train()
    return total / max(1, count)


def _samples(model, formatter, layout: str, val_items: list, device: str, stopper) -> list:
    """Answers to a few held-out prompts, shown to the user as a first impression."""
    samples = []
    model.eval()
    for item in val_items[:SAMPLE_COUNT]:
        if stopper.should_stop():
            break
        if layout == "text":
            prompt = formatter.tok.decode(item[:TEXT_PROMPT_TOKENS], skip_special_tokens=True)
            text = prompt
        else:
            last = max(i for i, m in enumerate(item) if m["role"] == "assistant")
            prompt = item[last - 1]["content"]
            text = formatter.render(item[:last], generation_prompt=True)
        answer = generate(model, formatter, text, device)
        log(f"{prompt}\n→ {answer}", "sample")
        samples.append({"prompt": prompt, "answer": answer})
    return samples


def train(cfg: dict, stopper) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    data, tc = cfg["data"], cfg.get("train", {})
    out_dir, model_id = cfg["output_dir"], cfg["model_id"]
    seed = int(tc.get("seed", 42))
    set_seed(seed)
    epochs = max(1, int(tc.get("epochs") or 1))
    batch_size = max(1, int(tc.get("batch_size") or 2))
    accum = max(1, int(tc.get("grad_accum") or 1))
    max_length = max(32, int(tc.get("max_length") or 512))
    layout = guess_layout(data)

    # ---- data first: a problem with the file should not wait for a big download
    stage("prepare", t("Читаем примеры…", "Reading the examples…"))
    raw = _read_documents(data) if layout == "text" else load_conversations(data, layout)
    if not raw:
        raise FriendlyError(t("Не найдено ни одного примера для обучения.", "No training examples found."), code="data")

    model_path = ensure_hf_model(model_id, stopper)
    stage("load", t("Загружаем модель…", "Loading the model…"))
    device = pick_device(tc.get("device", "Auto"))
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if layout != "text" and not tokenizer.chat_template:
        tokenizer.chat_template = GENERIC_TEMPLATE
        log(t("У модели нет шаблона диалога — используем простой универсальный.",
              "The model has no chat template — using a simple generic one."))
    formatter = ChatFormatter(tokenizer)

    # ---- tokenize and split
    if layout == "text":
        examples = encode_text_blocks(tokenizer, raw, max_length)
        sample_sources = [ids for ids, _ in examples]
    else:
        examples, sample_sources = [], []
        too_long = 0
        for conversation in raw:
            ids, labels = formatter.encode(conversation)
            too_long += len(ids) > max_length
            examples.append((ids[:max_length], labels[:max_length]))
            sample_sources.append(conversation)
        if too_long:
            log(t(f"Примеров длиннее {max_length} токенов: {too_long} — их конец обрезан.",
                  f"Examples longer than {max_length} tokens: {too_long} — their ends are cut off."), "warn")
    keep = [i for i, (_, labels) in enumerate(examples) if any(x != IGNORE for x in labels[1:])]
    if len(keep) < len(examples):
        log(t(f"Пропущено примеров, где после обрезки не осталось ответа: {len(examples) - len(keep)}. "
              "Увеличьте «длину текста» в настройках.",
              f"Skipped examples with no answer left after cutting: {len(examples) - len(keep)}. "
              "Increase “text length” in the settings."), "warn")
    if len(keep) < 2:
        raise FriendlyError(t("Слишком мало примеров для обучения: нужно хотя бы 2.",
                              "Too few training examples: at least 2 are needed."), code="data")
    train_idx, val_idx = split_indices(len(keep), data.get("val_split", 0.15), seed)
    train_idx += val_idx[MAX_VAL_EXAMPLES:]
    val_idx = val_idx[:MAX_VAL_EXAMPLES]
    train_set = [examples[keep[i]] for i in train_idx]
    val_set = [examples[keep[i]] for i in val_idx]
    val_sources = [sample_sources[keep[i]] for i in val_idx]
    log(t(f"Примеров для обучения: {len(train_set)}, для проверки: {len(val_set)}.",
          f"Training examples: {len(train_set)}, validation examples: {len(val_set)}."))

    # ---- model + LoRA adapter
    params_b = estimate_params_b(model_path)
    dtype = choose_dtype(device, params_b)
    four_bit = bool(tc.get("use_4bit")) and four_bit_available(device)
    if tc.get("use_4bit") and not four_bit:
        log(t("Сжатие 4-bit доступно только на видеокартах NVIDIA с пакетом bitsandbytes — учим без него.",
              "4-bit compression needs an NVIDIA GPU with the bitsandbytes package — training without it."), "warn")
    model = load_base_model(model_path, device, dtype, four_bit)
    model.config.use_cache = False
    checkpointing = device == "cuda" and params_b > 1  # trades ~30% speed for much less GPU memory
    if four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=checkpointing,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    elif checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora_r = max(1, int(tc.get("lora_r") or 16))
    model = get_peft_model(model, LoraConfig(
        r=lora_r, lora_alpha=int(tc.get("lora_alpha") or lora_r * 2), lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    log(t(f"Учим {trainable / 1e6:.1f} млн параметров из {total / 1e6:.0f} млн ({trainable / total:.2%}).",
          f"Training {trainable / 1e6:.1f}M of {total / 1e6:.0f}M parameters ({trainable / total:.2%})."))

    collate = _collate(tokenizer.pad_token_id)
    loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size, collate_fn=collate)
    steps_per_epoch = math.ceil(len(loader) / accum)
    total_steps = epochs * steps_per_epoch
    eval_points = {math.ceil(steps_per_epoch * k / EVALS_PER_EPOCH) for k in range(1, EVALS_PER_EPOCH + 1)}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(tc.get("learning_rate") or 2e-4), weight_decay=0.0)
    scheduler = warmup_schedule(optimizer, total_steps, warmup_frac=0.05)
    autocast, scaler = mixed_precision(device)

    system_prompt = (data.get("system_prompt") or "").strip()
    meta = {
        "task": "chat",
        "model_id": model_id,
        "base_model": model_id,
        "base_model_path": os.path.abspath(model_path),
        "adapter_dir": ADAPTER_DIR,
        "use_4bit": four_bit,
        "layout": layout,
        "system_prompt": system_prompt,
        "max_length": max_length,
        "samples": [],
        "metrics": {},
    }
    metrics = {"train_examples": len(train_set), "val_examples": len(val_set), "epochs_done": 0}

    def save():
        stage("save", t("Сохраняем адаптер…", "Saving the adapter…"))
        model.save_pretrained(os.path.join(out_dir, ADAPTER_DIR))
        tokenizer.save_pretrained(os.path.join(out_dir, ADAPTER_DIR))
        save_meta(out_dir, dict(meta, metrics=metrics))

    # ---- training loop
    stage("train", t("Обучаем модель…", "Training the model…"))
    model.train()
    progress = Progress(total_steps)
    step, stopped = 0, False
    for epoch in range(epochs):
        losses, epoch_step = [], 0
        for i, batch in enumerate(loader):
            if stopper.should_stop():
                stopped = True
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast():
                loss = model(**batch).loss
            backward(loss / accum, scaler)
            losses.append(loss.item())
            epoch_end = i + 1 == len(loader)
            if (i + 1) % accum and not epoch_end:
                continue
            optimizer_step(optimizer, scheduler, scaler, params)
            step += 1
            epoch_step += 1
            position = epoch + (i + 1) / len(loader)
            progress.update(step, loss=sum(losses) / len(losses), epoch=position, lr=scheduler.get_last_lr()[0])
            losses = []
            if epoch_step in eval_points:
                val_loss = _val_loss(model, val_loader, device, autocast)
                metrics.update(val_loss=val_loss, perplexity=math.exp(min(val_loss, 50)))
                metric("val_loss", val_loss, step=step, epoch=position)
                metric("val_perplexity", metrics["perplexity"], step=step, epoch=position)
        if stopped and step == 0:
            raise StopRequested()
        if not stopped:
            metrics["epochs_done"] = epoch + 1
            log(t(f"Эпоха {epoch + 1}/{epochs} завершена.", f"Epoch {epoch + 1}/{epochs} finished."))
        save()
        if stopped:
            log(t("Остановлено — адаптер сохранён, модель можно проверить.",
                  "Stopped — the adapter is saved, you can try the model."))
            break
        if epoch + 1 < epochs:
            stage("train", t("Обучаем модель…", "Training the model…"))

    # ---- a first impression: answers to a few held-out prompts
    if not stopped:
        stage("evaluate", t("Пробуем модель на примерах…", "Trying the model on examples…"))
        model.config.use_cache = True
        meta["samples"] = _samples(model, formatter, layout, val_sources, device, stopper)
        save_meta(out_dir, dict(meta, metrics=metrics))
    done(out_dir, metrics, stopped=stopped)
