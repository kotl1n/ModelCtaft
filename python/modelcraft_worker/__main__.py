"""Command line entry: ``python -m modelcraft_worker <command>``.

Commands
    env                              report Python / packages / GPU
    train  --config run.json         train a model
    serve  --model-dir DIR           load a model, answer requests from stdin
    export --model-dir DIR --format  convert a trained model (merged, onnx…)
"""

import argparse
import json
import os
import sys

from .events import StopRequested, done, report_exception


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="modelcraft_worker")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    p_train = sub.add_parser("train")
    p_train.add_argument("--config", required=True)
    p_serve = sub.add_parser("serve")
    p_serve.add_argument("--model-dir", required=True)
    p_export = sub.add_parser("export")
    p_export.add_argument("--model-dir", required=True)
    p_export.add_argument("--format", required=True)
    args = parser.parse_args(argv)

    try:
        if args.cmd == "env":
            from . import env_info

            env_info.run()
        elif args.cmd == "train":
            with open(args.config, encoding="utf-8") as fh:
                cfg = json.load(fh)
            return train(cfg)
        elif args.cmd == "serve":
            from . import serve

            serve.run(args.model_dir)
        elif args.cmd == "export":
            from . import export

            export.run(args.model_dir, args.format)
        return 0
    except KeyboardInterrupt:
        return 130
    except BaseException as exc:  # noqa: BLE001 — every error must reach the UI
        report_exception(exc)
        return 1


def train(cfg: dict) -> int:
    from .events import Stopper

    task = cfg["task"]
    stopper = Stopper(cfg.get("stop_file"))
    os.makedirs(cfg["output_dir"], exist_ok=True)
    if task == "tabular":
        from . import task_tabular as module
    elif task == "image_classification":
        from . import task_image as module
    elif task == "text_classification":
        from . import task_text as module
    elif task == "chat":
        from . import task_chat as module
    else:
        raise ValueError(f"unknown task {task}")
    try:
        module.train(cfg, stopper)
    except StopRequested:
        # Stopped before anything was trained (e.g. during the model download).
        done(cfg["output_dir"], stopped=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
