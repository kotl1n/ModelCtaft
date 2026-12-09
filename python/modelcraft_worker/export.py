"""`export` command: converts a trained model into a format other programs can use.

* chat ``merged`` — the LoRA adapter is merged into the base model and saved as a
  normal Hugging Face model (safetensors) with an Ollama ``Modelfile`` and a README;
* text / image ``onnx`` — ``model.onnx`` via ``torch.onnx.export``;
* tabular ``onnx`` — ``model.onnx`` via skl2onnx.

A missing converter package (onnx, onnxscript, skl2onnx) surfaces as a
``missing_package`` error so the UI can offer to install it.
"""

import inspect
import os
import re
import shutil

from .common import ensure_hf_model, load_meta, pick_device
from .events import FriendlyError, done, log, stage, t

ONNX_FILE = "model.onnx"
OPSET = 17

README = """ModelCraft — дообученная модель / fine-tuned model
=====================================================

RU
--
В этой папке — полная модель (адаптер LoRA уже встроен) в формате Hugging Face (safetensors).

• Ollama: откройте терминал в этой папке и выполните
      ollama create {name} -f Modelfile
      ollama run {name}
  (Ollama умеет импортировать safetensors для популярных архитектур: Llama, Qwen, Mistral, Gemma, Phi.)
• LM Studio: программе нужен формат GGUF. Сконвертируйте папку скриптом convert_hf_to_gguf.py
  из проекта llama.cpp и положите полученный .gguf в папку моделей LM Studio
  (на Mac с Apple Silicon LM Studio может открыть safetensors напрямую через MLX).
• Python (transformers):
      from transformers import pipeline
      chat = pipeline("text-generation", model=r"{path}")
      print(chat([{{"role": "user", "content": "Привет!"}}], max_new_tokens=200))

EN
--
This folder holds the complete model (the LoRA adapter is merged in) in Hugging Face format (safetensors).

• Ollama: open a terminal in this folder and run
      ollama create {name} -f Modelfile
      ollama run {name}
  (Ollama imports safetensors for popular architectures: Llama, Qwen, Mistral, Gemma, Phi.)
• LM Studio needs the GGUF format. Convert this folder with llama.cpp's convert_hf_to_gguf.py
  and put the resulting .gguf into LM Studio's models folder
  (on Apple Silicon Macs LM Studio can also open safetensors directly via MLX).
• Python (transformers):
      from transformers import pipeline
      chat = pipeline("text-generation", model=r"{path}")
      print(chat([{{"role": "user", "content": "Hello!"}}], max_new_tokens=200))
"""


# --------------------------------------------------------------------------- chat → merged model

def _merged(model_dir: str, meta: dict) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from .task_chat import checkpoint_dtype, choose_dtype, estimate_params_b, load_base_model

    base_path = meta.get("base_model_path") or ""
    if not os.path.isdir(base_path):
        base_path = ensure_hf_model(meta["base_model"])
    device = pick_device("Auto", quiet=True)
    # Merging needs real (not 4-bit) weights; float32 on the CPU for exact arithmetic.
    dtype = torch.float32 if device == "cpu" else choose_dtype(device, estimate_params_b(base_path))
    stage("load", t("Загружаем базовую модель и адаптер…", "Loading the base model and the adapter…"))
    model = load_base_model(base_path, device, dtype, four_bit=False)
    adapter = os.path.join(model_dir, meta.get("adapter_dir", "adapter"))
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    published = getattr(torch, checkpoint_dtype(base_path), None)
    if isinstance(published, torch.dtype) and published in (torch.float16, torch.bfloat16):
        model = model.to(published)  # keep the original file size

    stage("export", t("Сохраняем полную модель…", "Saving the full model…"))
    out = os.path.join(model_dir, "merged")
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)

    system = (meta.get("system_prompt") or "").replace('"""', "'''")
    with open(os.path.join(out, "Modelfile"), "w", encoding="utf-8") as fh:
        fh.write("# ollama create my-model -f Modelfile\nFROM .\nPARAMETER temperature 0.7\n")
        if system:
            fh.write(f'SYSTEM """{system}"""\n')
    run_name = os.path.basename(os.path.dirname(os.path.abspath(model_dir))).lower()
    name = "modelcraft-" + (re.sub(r"[^a-z0-9._-]+", "-", run_name).strip("-") or "model")  # Ollama wants ASCII
    with open(os.path.join(out, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(README.format(name=name, path=os.path.abspath(out)))
    return out


# --------------------------------------------------------------------------- ONNX

def _torch_onnx(module, args: tuple, path: str, input_names: list, dynamic_axes: dict) -> None:
    import torch

    kwargs = dict(input_names=input_names, output_names=["logits"], dynamic_axes=dynamic_axes, opset_version=OPSET)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # the classic exporter: dynamic_axes work, needs only the `onnx` package
    with torch.no_grad():
        torch.onnx.export(module, args, path, **kwargs)


def _image_onnx(model_dir: str, meta: dict) -> str:
    import torch

    from .task_image import build_model

    model = build_model(meta["arch"], len(meta["classes"]), pretrained=False)
    model.load_state_dict(torch.load(os.path.join(model_dir, meta.get("model_file", "model.pt")),
                                     map_location="cpu", weights_only=True))
    model.eval()
    size = int(meta["image_size"])
    path = os.path.join(model_dir, ONNX_FILE)
    _torch_onnx(model, (torch.randn(1, 3, size, size),), path, ["image"],
                {"image": {0: "batch"}, "logits": {0: "batch"}})
    return path


def _text_onnx(model_dir: str, meta: dict) -> str:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, attn_implementation="eager").eval()
    sample = tokenizer(["пример текста для экспорта"], return_tensors="pt")
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in sample]

    class LogitsOnly(torch.nn.Module):  # positional inputs in, plain logits out
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, *inputs):
            return self.model(**dict(zip(names, inputs))).logits

    path = os.path.join(model_dir, ONNX_FILE)
    axes = {n: {0: "batch", 1: "sequence"} for n in names}
    axes["logits"] = {0: "batch"}
    _torch_onnx(LogitsOnly(), tuple(sample[n] for n in names), path, names, axes)
    return path


def _tabular_onnx(model_dir: str, meta: dict) -> str:
    import joblib
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

    pipe = joblib.load(os.path.join(model_dir, meta.get("model_file", "model.joblib")))
    # One input per column: numbers as float, categories as strings (empty → "").
    inputs = [(f["name"], FloatTensorType([None, 1]) if f["kind"] == "num" else StringTensorType([None, 1]))
              for f in meta["features"]]
    options = {id(pipe.steps[-1][1]): {"zipmap": False}} if meta["problem"] == "classification" else None
    try:
        onx = convert_sklearn(pipe, initial_types=inputs, options=options, target_opset=OPSET)
    except ImportError:
        raise  # a missing converter package → "missing_package", the UI offers to install it
    except Exception as exc:
        raise FriendlyError(
            t("Эту модель не получилось перевести в ONNX.", "This model could not be converted to ONNX."),
            hint=t("Градиентный бустинг с текстовыми колонками пока не переводится в ONNX. "
                   "Обучите модель «Случайный лес» или «Линейная» — они поддерживают ONNX.",
                   "Gradient boosting with text columns can't be converted to ONNX yet. "
                   "Train a “Random forest” or “Linear” model — they support ONNX."),
        ) from exc
    path = os.path.join(model_dir, ONNX_FILE)
    with open(path, "wb") as fh:
        fh.write(onx.SerializeToString())
    return path


EXPORTERS = {
    ("chat", "merged"): _merged,
    ("image_classification", "onnx"): _image_onnx,
    ("text_classification", "onnx"): _text_onnx,
    ("tabular", "onnx"): _tabular_onnx,
}


def run(model_dir: str, fmt: str) -> None:
    meta = load_meta(model_dir)
    exporter = EXPORTERS.get((meta["task"], fmt))
    if exporter is None:
        raise FriendlyError(t(f"Экспорт в формат «{fmt}» для этой модели не поддерживается.",
                              f"Export to “{fmt}” is not supported for this model."))
    stage("export", t("Экспортируем модель…", "Exporting the model…"))
    result = exporter(model_dir, meta)
    result = os.path.abspath(result)
    log(t(f"Готово: {result}", f"Done: {result}"))
    done(result)
