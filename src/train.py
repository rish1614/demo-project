"""
Train the surgical tool classifier on Cholec-tinytools using a single GPU, or
the CPU where no GPU is present.

    python src/train.py --config configs/exp001_baseline.yaml
    python src/train.py --config configs/exp001_baseline.yaml --set train.epochs=2
    python src/train.py --config configs/exp001_baseline.yaml --resume

All output produced by a run is written to a single directory:

    runs/<run.name>_<jobid>/
        config.yaml     the fully resolved configuration and its originating commit
        metrics.json    the final summary, in a single machine-readable file
        metrics.csv     the per-epoch history, one row per epoch
        train.log       a copy of the standard output
        last.pt         the checkpoint used by --resume
        best.pt         the checkpoint with the highest validation macro-F1

Nothing is written outside that directory, so an unwanted run may be removed by
deleting a single path, with no further consequences.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as config_mod
from data import build_loaders, class_weights
from metrics import ConfusionMatrix, format_per_class
from model import build_model, count_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent


# ── Setup helpers ─────────────────────────────────────────────────────────────

def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # This reduces throughput by 10 to 20 per cent, which is warranted for a
        # result intended for publication.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def make_run_dir(cfg: dict) -> Path:
    """Construct runs/<name>_<jobid>. Array tasks receive distinct directories."""
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    array_id = os.environ.get("SLURM_ARRAY_TASK_ID")
    suffix = f"{job_id}_{array_id}" if array_id else job_id
    root = Path(cfg["run"].get("output_root") or (REPO_ROOT / "runs"))
    run_dir = root / f"{cfg['run']['name']}_{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def setup_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(run_dir / "train.log")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def pick_device(cfg: dict, logger: logging.Logger) -> torch.device:
    """Raise an error rather than train on the CPU without comment.

    A job that requested a GPU and did not receive one is in error, and should
    not fall back silently. The most costly failures on a cluster are those that
    nevertheless produce a plausible figure.
    """
    want = cfg["train"].get("device", "auto")
    if want == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)} "
                    f"(capability sm_{''.join(map(str, torch.cuda.get_device_capability(0)))})")
        return torch.device("cuda")
    if want == "cuda" or os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE"):
        raise RuntimeError(
            "This job requested a GPU, but torch.cuda.is_available() returns False.\n"
            "The usual causes are the omission of --gres=gpu:1 from the sbatch "
            "script, or a pytorch module that does not match the GPU architecture "
            "of this node.\n"
            "Verify with:  nvidia-smi  and  module list"
        )
    logger.warning("No GPU detected. Running on the CPU, which is adequate for a "
                   "preliminary check but not for training.")
    return torch.device("cpu")


# ── Train / eval ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, scaler, device, num_classes,
              train: bool) -> tuple[float, ConfusionMatrix]:
    model.train(train)
    confusion = ConfusionMatrix(num_classes)
    total_loss, seen = 0.0, 0
    use_amp = scaler is not None and scaler.is_enabled()

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            seen += images.size(0)
            confusion.update(labels, logits.argmax(1))

    return (total_loss / max(seen, 1)), confusion


def save_checkpoint(path: Path, model, optimizer, scaler, epoch: int,
                    best_metric: float, cfg: dict) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_metric": best_metric,
            "config": cfg,
        },
        path,
    )


def load_checkpoint(path: Path, model, optimizer, scaler, device) -> tuple[int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt["epoch"], ckpt.get("best_metric", 0.0)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--config", required=True, help="experiment YAML (merged over base.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="one-off override, repeatable")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt if present")
    parser.add_argument("--run-dir", default=None, help="override the run directory")
    args = parser.parse_args()

    cfg = config_mod.load(args.config, args.overrides)

    run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(cfg)
    config_mod.snapshot(cfg, run_dir)
    logger = setup_logging(run_dir)

    prov = config_mod.provenance()
    logger.info("=" * 68)
    logger.info(f"run        : {cfg['run']['name']}   ({cfg['run'].get('description', '')})")
    logger.info(f"run dir    : {run_dir}")
    logger.info(f"config     : {args.config}" + (f"  +overrides {args.overrides}" if args.overrides else ""))
    logger.info(f"git        : {prov['git_commit'][:8] if prov['git_commit'] else 'n/a'}"
                f"{' (UNCOMMITTED: results not reproducible)' if prov['git_dirty'] else ''}"
                f"  branch={prov['git_branch']}")
    logger.info(f"slurm job  : {prov['slurm_job_id'] or 'n/a'}  node={prov['hostname']}")
    logger.info(f"torch      : {torch.__version__}  cuda={torch.version.cuda}")
    logger.info("=" * 68)

    set_seed(cfg["train"]["seed"], cfg["train"].get("deterministic", False))
    device = pick_device(cfg, logger)

    loaders, classes, info = build_loaders(cfg)
    num_classes = len(classes)
    logger.info(f"data       : {info['root']}")
    logger.info(f"splits     : {info['sizes']}  num_workers={info['num_workers']} "
                f"pin_memory={info['pin_memory']}")
    logger.info(f"train dist : {info['train_class_counts']}")

    model = build_model(cfg, num_classes).to(device)
    logger.info(f"model      : {cfg['model']['name']}  {count_parameters(model):,} params")

    weights = None
    if cfg["data"].get("class_weights", False):
        base_ds = loaders["train"].dataset
        base_ds = base_ds.dataset if hasattr(base_ds, "dataset") else base_ds
        weights = class_weights(base_ds, num_classes).to(device)
        logger.info("class wts  : " + ", ".join(
            f"{c}={w:.2f}" for c, w in zip(classes, weights.tolist())))
    criterion = nn.CrossEntropyLoss(weight=weights)

    opt_name = cfg["train"]["optimizer"].lower()
    if opt_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=cfg["train"]["lr"],
                              momentum=cfg["train"].get("momentum", 0.9),
                              weight_decay=cfg["train"].get("weight_decay", 0.0))
    elif opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=cfg["train"]["lr"],
                               weight_decay=cfg["train"].get("weight_decay", 0.0))
    else:
        raise ValueError(f"unknown train.optimizer: {opt_name!r} (expected sgd or adam)")

    # Mixed precision is advantageous only on devices with tensor cores, that is
    # the V100 and later. On the K80 nodes it is at best neutral, so it remains a
    # configuration parameter rather than a default.
    amp_enabled = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
    #scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None
    scaler = None
    logger.info(f"optimizer  : {opt_name} lr={cfg['train']['lr']}  amp={amp_enabled}")

    start_epoch, best_metric = 0, 0.0
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if args.resume and last_path.exists():
        start_epoch, best_metric = load_checkpoint(last_path, model, optimizer, scaler, device)
        logger.info(f"resumed    : from epoch {start_epoch} (best macro-F1 {best_metric:.4f})")
    elif args.resume:
        logger.info(f"resumed    : no checkpoint at {last_path}, starting fresh")

    epochs = cfg["train"]["epochs"]
    history_path = run_dir / "metrics.csv"
    write_header = not history_path.exists()
    history_fh = open(history_path, "a", newline="")
    writer = csv.writer(history_fh)
    if write_header:
        writer.writerow(["epoch", "train_loss", "train_acc", "train_macro_f1",
                         "val_loss", "val_acc", "val_macro_f1", "seconds"])

    logger.info(f"training   : {epochs} epochs, batch size {cfg['train']['batch_size']}")
    logger.info("-" * 68)

    best_val_summary = None
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        tr_loss, tr_cm = run_epoch(model, loaders["train"], criterion, optimizer,
                                   scaler, device, num_classes, train=True)
        vl_loss, vl_cm = run_epoch(model, loaders["val"], criterion, optimizer,
                                   scaler, device, num_classes, train=False)
        elapsed = time.time() - t0

        tr_f1, vl_f1 = tr_cm.macro_f1(), vl_cm.macro_f1()
        logger.info(
            f"epoch {epoch + 1:>3}/{epochs}  "
            f"train loss {tr_loss:.4f} acc {tr_cm.accuracy():.3f} f1 {tr_f1:.3f}  |  "
            f"val loss {vl_loss:.4f} acc {vl_cm.accuracy():.3f} f1 {vl_f1:.3f}  "
            f"({elapsed:.1f}s)"
        )
        writer.writerow([epoch + 1, f"{tr_loss:.6f}", f"{tr_cm.accuracy():.6f}",
                         f"{tr_f1:.6f}", f"{vl_loss:.6f}", f"{vl_cm.accuracy():.6f}",
                         f"{vl_f1:.6f}", f"{elapsed:.2f}"])
        history_fh.flush()

        save_checkpoint(last_path, model, optimizer, scaler, epoch + 1, best_metric, cfg)
        if vl_f1 > best_metric:
            best_metric = vl_f1
            best_val_summary = vl_cm.summary(classes)
            save_checkpoint(best_path, model, optimizer, scaler, epoch + 1, best_metric, cfg)
            logger.info(f"             new best val macro-F1 {best_metric:.4f} -> best.pt")

    history_fh.close()
    logger.info("-" * 68)

    # Final evaluation on the test split, using the best checkpoint rather than
    # the most recent one.
    if best_path.exists():
        load_checkpoint(best_path, model, optimizer, scaler, device)
    te_loss, te_cm = run_epoch(model, loaders["test"], criterion, optimizer,
                               scaler, device, num_classes, train=False)
    test_summary = te_cm.summary(classes)
    logger.info(f"TEST       : loss {te_loss:.4f}  acc {test_summary['accuracy']:.4f}  "
                f"macro-F1 {test_summary['macro_f1']:.4f}")
    logger.info(format_per_class(test_summary))

    payload = {
        "run_name": cfg["run"]["name"],
        "description": cfg["run"].get("description", ""),
        "classes": classes,
        "best_val_macro_f1": best_metric,
        "best_val": best_val_summary,
        "test_loss": te_loss,
        "test": test_summary,
        "epochs_completed": epochs,
        "config": cfg,
        "provenance": prov,
        "data_info": {k: v for k, v in info.items() if k != "samplers"},
    }
    with open(run_dir / "metrics.json", "w") as fh:
        json.dump(payload, fh, indent=2)

    logger.info(f"done       : {run_dir}/metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
