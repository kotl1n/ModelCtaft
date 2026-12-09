"""Text classification: fine-tune a Hugging Face model (BERT-like encoder or any model
with a sequence-classification head) on a table of labelled texts.

The result is a regular Hugging Face model folder (``save_pretrained``) plus
``modelcraft.json``, so it can also be used outside ModelCraft.
"""

import math

import torch

from .common import (backward, cpu_state, ensure_hf_model, evaluate_classifier, label_str, mixed_precision,
                     optimizer_step, pick_device, read_table, save_meta, set_seed, split_indices, warmup_schedule)
from .events import FriendlyError, Progress, StopRequested, done, log, metric, stage, t

STOP_EVAL_BATCHES = 20  # if stopped before the first epoch ends, check on a few batches only


def _load_examples(data: dict):
    import pandas as pd

    df = read_table(data)
    text_col, label_col = data.get("text_col") or "", data.get("label_col") or ""
    for col, what_ru, what_en in ((text_col, "текстом", "the text"), (label_col, "ответом (категорией)", "the label")):
        if col not in df.columns:
            raise FriendlyError(
                t(f"Не выбрана колонка с {what_ru}.", f"The column with {what_en} is not chosen."),
                code="data",
                hint=t("Укажите колонки на шаге «Данные».", "Choose the columns on the “Data” step."),
            )
    texts, labels = [], []
    for text, label in zip(df[text_col], df[label_col]):
        if pd.isna(text) or pd.isna(label):
            continue
        text, label = str(text).strip(), label_str(label)
        if text and label:
            texts.append(text)
            labels.append(label)
    if len(texts) < len(df):
        log(t(f"Пропущено строк без текста или категории: {len(df) - len(texts)}.",
              f"Skipped rows without text or label: {len(df) - len(texts)}."))
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise FriendlyError(t("Нужно хотя бы две разные категории.", "At least two different labels are needed."),
                            code="data")
    if len(texts) < 10:
        raise FriendlyError(t("Слишком мало примеров: нужно хотя бы 10.", "Too few examples: at least 10 are needed."),
                            code="data")
    return texts, labels, classes


def _max_length(requested: int, tokenizer, config) -> int:
    """The requested length, but never more than the model can read."""
    limits = [requested]
    if 0 < (getattr(tokenizer, "model_max_length", 0) or 0) < 100_000:
        limits.append(tokenizer.model_max_length)
    if getattr(config, "max_position_embeddings", None):
        limits.append(config.max_position_embeddings)
    return max(8, min(limits))


def _collate(tokenizer, max_length: int):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc

    return collate


def _logits(model, loader, device, autocast, max_batches=None):
    """Yields (logits, labels) for ``evaluate_classifier``."""
    model.eval()
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        with autocast():
            yield model(**batch).logits, labels


def train(cfg: dict, stopper) -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    data, tc = cfg["data"], cfg.get("train", {})
    out_dir = cfg["output_dir"]
    seed = int(tc.get("seed", 42))
    set_seed(seed)
    epochs = max(1, int(tc.get("epochs") or 3))
    batch_size = max(1, int(tc.get("batch_size") or 8))
    accum = max(1, int(tc.get("grad_accum") or 1))

    stage("prepare", t("Читаем тексты…", "Reading the texts…"))
    texts, labels, classes = _load_examples(data)
    label_ids = [classes.index(label) for label in labels]
    train_idx, val_idx = split_indices(len(texts), data.get("val_split", 0.15), seed, labels=label_ids)
    train_set = [(texts[i], label_ids[i]) for i in train_idx]
    val_set = [(texts[i], label_ids[i]) for i in val_idx]
    log(t(f"Категорий: {len(classes)}. Текстов для обучения: {len(train_set)}, для проверки: {len(val_set)}.",
          f"Labels: {len(classes)}. Training texts: {len(train_set)}, validation texts: {len(val_set)}."))

    model_path = ensure_hf_model(cfg["model_id"], stopper)
    stage("load", t("Загружаем модель…", "Loading the model…"))
    device = pick_device(tc.get("device", "Auto"))
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(classes),
        id2label=dict(enumerate(classes)),
        label2id={c: i for i, c in enumerate(classes)},
        ignore_mismatched_sizes=True,  # the original head has a different number of classes
    )
    if tokenizer.pad_token is None:  # GPT-like models have no padding token
        tokenizer.pad_token = tokenizer.eos_token
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    max_length = _max_length(int(tc.get("max_length") or 256), tokenizer, model.config)

    collate = _collate(tokenizer, max_length)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size * 2, collate_fn=collate)
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    total_steps = epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc.get("learning_rate") or 3e-5), weight_decay=0.01)
    scheduler = warmup_schedule(optimizer, total_steps, warmup_frac=0.1, kind="linear")
    autocast, scaler = mixed_precision(device)
    params = list(model.parameters())

    stage("train", t("Обучаем модель…", "Training the model…"))
    progress = Progress(total_steps)
    best, step, epochs_done, stopped = None, 0, 0, False
    for epoch in range(epochs):
        model.train()
        losses = []
        for i, batch in enumerate(train_loader):
            if stopper.should_stop():
                stopped = True
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast():
                loss = model(**batch).loss
            backward(loss / accum, scaler)
            losses.append(loss.item())
            if (i + 1) % accum == 0 or i + 1 == len(train_loader):
                optimizer_step(optimizer, scheduler, scaler, params)
                step += 1
                progress.update(step, loss=sum(losses) / len(losses), epoch=epoch + (i + 1) / len(train_loader),
                                lr=scheduler.get_last_lr()[0])
                losses = []
        if stopped and step == 0:
            raise StopRequested()
        if stopped and best is not None:
            break  # keep the best finished epoch
        stage("evaluate", t("Проверяем на отложенных текстах…", "Checking on held-out texts…"))
        result = evaluate_classifier(
            _logits(model, val_loader, device, autocast, max_batches=STOP_EVAL_BATCHES if stopped else None),
            len(classes))
        if not stopped:
            epochs_done += 1
        for name in ("loss", "accuracy", "f1"):
            metric(f"val_{name}", result[name], step=step, epoch=epoch + 1)
        log(t(f"Эпоха {epoch + 1}/{epochs}: точность {result['accuracy']:.1%}, F1 {result['f1']:.3f}.",
              f"Epoch {epoch + 1}/{epochs}: accuracy {result['accuracy']:.1%}, F1 {result['f1']:.3f}."))
        if best is None or (result["f1"], -result["loss"]) > (best["f1"], -best["loss"]):
            best = dict(result, state=cpu_state(model))
        if stopped:
            break
        if epoch + 1 < epochs:
            stage("train", t("Обучаем модель…", "Training the model…"))
    if stopped:
        log(t("Остановлено — сохраняем лучшую версию модели.", "Stopped — saving the best version of the model."))

    stage("save", t("Сохраняем модель…", "Saving the model…"))
    model.load_state_dict(best["state"])
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    counts = [label_ids[i] for i in train_idx]
    majority = max(range(len(classes)), key=counts.count)
    metrics = {
        "accuracy": best["accuracy"],
        "f1": best["f1"],
        "val_loss": best["loss"],
        "baseline_accuracy": sum(1 for _, label in val_set if label == majority) / len(val_set),
        "train_examples": len(train_set),
        "val_examples": len(val_set),
        "epochs_done": epochs_done,
    }
    save_meta(out_dir, {
        "task": "text_classification",
        "model_id": cfg["model_id"],
        "classes": classes,
        "max_length": max_length,
        "confusion": best["confusion"],
        "metrics": metrics,
    })
    done(out_dir, metrics, stopped=stopped)
