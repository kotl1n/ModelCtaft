"""`env` command: reports Python, packages and accelerator info as JSON."""

import importlib.metadata as md
import platform
import sys

from .events import emit

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "joblib", "openpyxl", "pillow",
    "torch", "torchvision", "transformers", "tokenizers", "safetensors", "accelerate",
    "huggingface_hub", "peft", "bitsandbytes", "onnx", "skl2onnx", "datasets",
]


def run():
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    torch_info = None
    if "torch" in packages:
        try:
            import torch

            torch_info = {
                "version": torch.__version__,
                "cuda": bool(torch.cuda.is_available()),
                "rocm": bool(getattr(torch.version, "hip", None)),
                "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
                "device": "",
                "vram_gb": 0.0,
            }
            if torch_info["cuda"]:
                props = torch.cuda.get_device_properties(0)
                torch_info["device"] = props.name
                torch_info["vram_gb"] = props.total_memory / 1024**3
            elif torch_info["mps"]:
                torch_info["device"] = "Apple GPU (MPS)"
            else:
                torch_info["device"] = "CPU"
        except Exception as exc:  # broken install: report instead of crashing
            torch_info = {"version": packages["torch"], "cuda": False, "rocm": False, "mps": False,
                          "device": f"error: {exc}", "vram_gb": 0.0}
    emit("env", data={
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "torch": torch_info,
    })
