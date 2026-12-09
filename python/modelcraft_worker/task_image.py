"""Image classification: fine-tune a pre-trained torchvision network.

Data: a folder with one sub-folder per class. If it contains ``train/`` and
``val/`` (or ``valid/``, ``validation/``, ``test/``) sub-folders, that ready-made
split is used; otherwise a stratified share of the images is held out.

``build_model``, ``load_rgb`` and ``eval_transform`` are reused by ``serve`` and
``export`` so the network is rebuilt exactly as it was trained.
"""

import os
import sys

import torch
from torch import nn

from .common import (backward, cpu_state, dataloader_workers, download_url, evaluate_classifier, mixed_precision,
                     optimizer_step, pick_device, save_meta, set_seed, split_indices, warmup_schedule)
from .events import FriendlyError, Progress, StopRequested, done, log, metric, stage, t

MODEL_FILE = "model.pt"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
TRAIN_DIRS = ("train", "training")
VAL_DIRS = ("val", "valid", "validation", "test")
MEAN = [0.485, 0.456, 0.406]  # ImageNet statistics the pre-trained networks expect
STD = [0.229, 0.224, 0.225]
STOP_EVAL_BATCHES = 20  # if stopped before the first epoch ends, check on a few batches only


# --------------------------------------------------------------------------- images

def load_rgb(path: str):
    """Opens any image as RGB: grayscale, CMYK, palette; transparency is put on white; EXIF rotation applied."""
    from PIL import Image, ImageFile, ImageOps

    ImageFile.LOAD_TRUNCATED_IMAGES = True  # a cut-off download is still a usable picture
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
            img = img.convert("RGBA")
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.getchannel("A"))
            return background
        return img.convert("RGB")


def eval_transform(size: int, mean=MEAN, std=STD):
    from torchvision import transforms as T

    return T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(mean, std)])


def _train_transform(size: int, augment: bool):
    from torchvision import transforms as T

    if not augment:
        return eval_transform(size)
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2, 0.02),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        try:
            image = load_rgb(path)
        except Exception as exc:  # broken file that passed the quick check: use the next picture instead
            print(f"Skipping unreadable image {path}: {exc}", file=sys.stderr)
            return self[(i + 1) % len(self.items)]
        return self.transform(image), label


# --------------------------------------------------------------------------- dataset discovery

def _visible_dirs(folder: str) -> list:
    return sorted(d for d in os.listdir(folder)
                  if os.path.isdir(os.path.join(folder, d)) and not d.startswith(".") and d != "__MACOSX")


def _images_in(folder: str) -> list:
    found = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__MACOSX")
        found += [os.path.join(root, n) for n in sorted(names)
                  if not n.startswith(".") and os.path.splitext(n)[1].lower() in IMAGE_EXT]
    return found


def _class_folders(folder: str) -> dict:
    classes = {}
    for name in _visible_dirs(folder):
        files = _images_in(os.path.join(folder, name))
        if files:
            classes[name] = files
    return classes


def _readable(path: str) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as img:
            img.size  # noqa: B018 — reading the header is enough to catch most broken files
        return True
    except Exception:
        return False


def _drop_unreadable(items: list) -> list:
    good, bad = [], []
    for item in items:
        (good if _readable(item[0]) else bad).append(item)
    if bad:
        shown = ", ".join(os.path.basename(path) for path, _ in bad[:5]) + ("…" if len(bad) > 5 else "")
        log(t(f"Не удалось открыть картинок: {len(bad)} ({shown}) — пропускаем их.",
              f"Could not open {len(bad)} images ({shown}) — skipped."), "warn")
    return good


def find_images(root: str, val_split: float, seed: int):
    """Returns (classes, train_items, val_items); items are (path, class_index)."""
    if not os.path.isdir(root):
        raise FriendlyError(t(f"Папка не найдена: {root}", f"Folder not found: {root}"), code="data")
    dirs = {d.lower(): d for d in _visible_dirs(root)}
    train_dir = next((dirs[d] for d in TRAIN_DIRS if d in dirs), None)
    val_dir = next((dirs[d] for d in VAL_DIRS if d in dirs), None)
    if train_dir and val_dir:
        train_map = _class_folders(os.path.join(root, train_dir))
        val_map = _class_folders(os.path.join(root, val_dir))
        classes = sorted(train_map)
        for extra in sorted(set(val_map) - set(train_map)):
            log(t(f"Категории «{extra}» нет в {train_dir}/ — её проверочные картинки пропускаем.",
                  f"Class “{extra}” is missing from {train_dir}/ — its validation images are skipped."), "warn")
        train_items = [(p, i) for i, c in enumerate(classes) for p in train_map[c]]
        val_items = [(p, i) for i, c in enumerate(classes) for p in val_map.get(c, [])]
        log(t(f"Используем готовое разделение: {train_dir}/ и {val_dir}/.",
              f"Using the ready-made split: {train_dir}/ and {val_dir}/."))
    else:
        class_map = _class_folders(root)
        classes = sorted(class_map)
        items = [(p, i) for i, c in enumerate(classes) for p in class_map[c]]
        train_idx, val_idx = split_indices(len(items), val_split, seed, labels=[label for _, label in items])
        train_items, val_items = [items[i] for i in train_idx], [items[i] for i in val_idx]
    if len(classes) < 2:
        raise FriendlyError(
            t("Нужно хотя бы две категории — по папке с картинками на каждую.",
              "At least two classes are needed — one folder of images for each."),
            code="data",
            hint=t("Пример: Данные/кошки/*.jpg и Данные/собаки/*.jpg", "Example: Data/cats/*.jpg and Data/dogs/*.jpg"),
        )
    train_items, val_items = _drop_unreadable(train_items), _drop_unreadable(val_items)
    if not train_items or not val_items:
        raise FriendlyError(t("Слишком мало картинок для обучения и проверки.", "Too few images to train and check."),
                            code="data")
    return classes, train_items, val_items


# --------------------------------------------------------------------------- model

def _head_path(model: nn.Module, arch: str) -> str:
    """Dotted name of the final classification layer."""
    if arch.startswith(("resnet", "resnext", "wide_resnet", "regnet")):
        return "fc"
    if arch.startswith(("mobilenet_v3", "efficientnet", "convnext")):
        return f"classifier.{len(model.classifier) - 1}"
    if arch.startswith("vit_"):
        return "heads.head"
    return [name for name, module in model.named_modules() if isinstance(module, nn.Linear)][-1]


def _pretrained_weights(arch: str, stopper=None):
    """ImageNet weights, downloaded with progress events into torch's usual cache."""
    from torchvision.models import get_model_weights

    weights = get_model_weights(arch).DEFAULT
    dest = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(weights.url))
    if not os.path.exists(dest):
        stage("download", t(f"Скачиваем предобученную модель {arch}…", f"Downloading the pre-trained model {arch}…"))
        download_url(weights.url, dest, stopper)
    return weights


def build_model(arch: str, num_classes: int, pretrained: bool, stopper=None) -> nn.Module:
    """A torchvision network with a fresh final layer for ``num_classes`` classes."""
    import torchvision

    if arch not in torchvision.models.list_models(module=torchvision.models):
        raise FriendlyError(t(f"Неизвестная модель для картинок: {arch}", f"Unknown image model: {arch}"), code="data")
    weights = _pretrained_weights(arch, stopper) if pretrained else None
    model = torchvision.models.get_model(arch, weights=weights)
    path = _head_path(model, arch)
    old = model.get_submodule(path)
    parent_path, _, child = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    setattr(parent, child, nn.Linear(old.in_features, num_classes))
    return model


def _train_mode(model: nn.Module, frozen: bool) -> None:
    model.train()
    if frozen:  # frozen BatchNorm layers must keep their ImageNet statistics
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def _logits(model, loader, device, autocast, max_batches=None):
    """Yields (logits, labels) for ``evaluate_classifier``."""
    model.eval()
    for b, (images, labels) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        with autocast():
            yield model(images.to(device)), labels.to(device)


# --------------------------------------------------------------------------- training

def train(cfg: dict, stopper) -> None:
    data, tc = cfg["data"], cfg.get("train", {})
    out_dir = cfg["output_dir"]
    seed = int(tc.get("seed", 42))
    set_seed(seed)
    arch = cfg.get("model_id") or "mobilenet_v3_large"
    size = int(tc.get("image_size") or 224)
    if arch.startswith("vit_") and size != 224:
        log(t("Модель ViT работает только с размером 224 — используем его.", "ViT models only work at size 224 — using it."))
        size = 224
    epochs = max(1, int(tc.get("epochs") or 3))
    batch_size = max(1, int(tc.get("batch_size") or 16))
    frozen = bool(tc.get("freeze_backbone"))

    stage("prepare", t("Ищем и проверяем картинки…", "Finding and checking the images…"))
    classes, train_items, val_items = find_images(data["path"], data.get("val_split", 0.15), seed)
    log(t(f"Категорий: {len(classes)} ({', '.join(classes[:10])}). Картинок для обучения: {len(train_items)}, "
          f"для проверки: {len(val_items)}.",
          f"Classes: {len(classes)} ({', '.join(classes[:10])}). Training images: {len(train_items)}, "
          f"validation images: {len(val_items)}."))

    device = pick_device(tc.get("device", "Auto"))
    model = build_model(arch, len(classes), pretrained=True, stopper=stopper)
    if frozen:
        head = _head_path(model, arch) + "."
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(head)
        log(t("Учим только последний слой модели — это быстро и хорошо работает на небольших данных.",
              "Training only the last layer — fast and works well on small datasets."))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]

    workers = dataloader_workers()
    loader_args = dict(num_workers=workers, pin_memory=device == "cuda", persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(
        ImageDataset(train_items, _train_transform(size, bool(tc.get("augment", True)))),
        batch_size=batch_size, shuffle=True, drop_last=len(train_items) > batch_size, **loader_args)
    val_loader = torch.utils.data.DataLoader(ImageDataset(val_items, eval_transform(size)),
                                             batch_size=batch_size * 2, shuffle=False, **loader_args)

    lr = float(tc.get("learning_rate") or 1e-3)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    scheduler = warmup_schedule(optimizer, total_steps, warmup_frac=0.05)
    autocast, scaler = mixed_precision(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    stage("train", t("Обучаем модель…", "Training the model…"))
    progress = Progress(total_steps)
    best, step, epochs_done, stopped = None, 0, 0, False
    for epoch in range(epochs):
        _train_mode(model, frozen)
        for i, (images, labels) in enumerate(train_loader):
            if stopper.should_stop():
                stopped = True
                break
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with autocast():
                loss = criterion(model(images), labels)
            backward(loss, scaler)
            optimizer_step(optimizer, scheduler, scaler, params)
            step += 1
            progress.update(step, loss=loss.item(), epoch=epoch + (i + 1) / steps_per_epoch,
                            lr=scheduler.get_last_lr()[0])
        if stopped and step == 0:
            raise StopRequested()
        if stopped and best is not None:
            break  # keep the best finished epoch, no time for a full check
        stage("evaluate", t("Проверяем на отложенных картинках…", "Checking on held-out images…"))
        result = evaluate_classifier(
            _logits(model, val_loader, device, autocast, max_batches=STOP_EVAL_BATCHES if stopped else None),
            len(classes))
        if not stopped:
            epochs_done += 1
        for name in ("loss", "accuracy", "f1"):
            metric(f"val_{name}", result[name], step=step, epoch=epoch + 1)
        log(t(f"Эпоха {epoch + 1}/{epochs}: точность на проверке {result['accuracy']:.1%}.",
              f"Epoch {epoch + 1}/{epochs}: validation accuracy {result['accuracy']:.1%}."))
        if best is None or (result["accuracy"], -result["loss"]) > (best["accuracy"], -best["loss"]):
            best = dict(result, state=cpu_state(model))
        if stopped:
            break
        if epoch + 1 < epochs:
            stage("train", t("Обучаем модель…", "Training the model…"))
    if stopped:
        log(t("Остановлено — сохраняем лучшую версию модели.", "Stopped — saving the best version of the model."))

    stage("save", t("Сохраняем модель…", "Saving the model…"))
    torch.save(best["state"], os.path.join(out_dir, MODEL_FILE))
    counts = [0] * len(classes)
    for _, label in train_items:
        counts[label] += 1
    majority = counts.index(max(counts))
    metrics = {
        "accuracy": best["accuracy"],
        "f1": best["f1"],
        "val_loss": best["loss"],
        "baseline_accuracy": sum(1 for _, label in val_items if label == majority) / len(val_items),
        "train_examples": len(train_items),
        "val_examples": len(val_items),
        "epochs_done": epochs_done,
    }
    save_meta(out_dir, {
        "task": "image_classification",
        "model_id": arch,
        "arch": arch,
        "classes": classes,
        "image_size": size,
        "mean": MEAN,
        "std": STD,
        "confusion": best["confusion"],
        "model_file": MODEL_FILE,
        "metrics": metrics,
    })
    done(out_dir, metrics, stopped=stopped)
