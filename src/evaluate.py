"""
Evaluate a saved checkpoint on a chosen split, without retraining.

    python src/evaluate.py --checkpoint runs/exp001_baseline_12345/best.pt
    python src/evaluate.py --checkpoint runs/.../best.pt --split val

This is useful when a reviewer requests a figure such as the per-class recall
some weeks after the run. The checkpoint carries its own configuration, so it is
not necessary to recall which configuration file produced it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_loaders
from metrics import ConfusionMatrix, format_per_class
from model import build_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]        # the configuration is stored alongside the weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, classes, _ = build_loaders(cfg)

    model = build_model(cfg, len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    confusion = ConfusionMatrix(len(classes))
    total_loss, seen = 0.0, 0

    with torch.no_grad():
        for images, labels in loaders[args.split]:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * images.size(0)
            seen += images.size(0)
            confusion.update(labels, logits.argmax(1))

    summary = confusion.summary(classes)
    summary["loss"] = total_loss / max(seen, 1)
    summary["split"] = args.split
    summary["checkpoint"] = str(ckpt_path)
    summary["trained_epochs"] = ckpt.get("epoch")

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"checkpoint : {ckpt_path}  (epoch {ckpt.get('epoch')})")
        print(f"config     : {cfg['run']['name']}")
        print(f"split      : {args.split}  ({seen} images)")
        print(f"loss       : {summary['loss']:.4f}")
        print(f"accuracy   : {summary['accuracy']:.4f}")
        print(f"macro-F1   : {summary['macro_f1']:.4f}")
        print(format_per_class(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
