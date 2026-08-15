"""
Multi-GPU training with DistributedDataParallel. This module must be launched
with torchrun rather than with python directly:

    torchrun --nproc_per_node=2 src/train_ddp.py --config configs/exp003_augment.yaml

────────────────────────────────────────────────────────────────────────────────
PLEASE READ BEFORE APPLYING THIS TO THE PRESENT DATASET
────────────────────────────────────────────────────────────────────────────────
Cholec-tinytools contains 1200 training images, and one epoch requires well under
a second on a single GPU. Distributing this work across two or four devices
increases the total time, because the cost of NCCL initialisation and of a
gradient all-reduce at every step is incurred in order to parallelise work that
was never the limiting factor.

This module is provided so that the mechanism is understood in advance of the
point at which it becomes necessary, and so that it can be observed in
operation. It is not recommended for this dataset.

Distributed training becomes appropriate when any of the following holds:
  - one epoch requires more than a few minutes on a single device;
  - the model does not fit in the memory of one device;
  - the workload is data-bound at scale rather than launch-bound.

Otherwise a single device should be used, and four experiments run concurrently
rather than one experiment across four devices. On this cluster the latter is
also the more practical arrangement, since students may hold one GPU at a time.

────────────────────────────────────────────────────────────────────────────────
The four requirements of distributed data-parallel training
────────────────────────────────────────────────────────────────────────────────
  1. Call init_process_group("nccl") and set the device from LOCAL_RANK.
  2. Apply DistributedSampler to the data and call sampler.set_epoch(epoch) at
     every epoch. Without this call, every epoch presents the same ordering on
     every rank.
  3. Restrict file writing and printing to rank 0, otherwise several processes
     contend for the same path.
  4. Reduce the metrics across ranks, otherwise rank 0 reports figures for its
     own partition alone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as config_mod
from data import build_loaders, class_weights
from metrics import ConfusionMatrix, format_per_class
from model import build_model, count_parameters
from train import make_run_dir, set_seed, setup_logging


def setup_ddp() -> tuple[int, int, int]:
    """The variables RANK, LOCAL_RANK, and WORLD_SIZE are supplied by torchrun."""
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError(
            "LOCAL_RANK is not set. This module was launched with python rather "
            "than torchrun. Use:  torchrun --nproc_per_node=N src/train_ddp.py ..."
        )
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return dist.get_rank(), dist.get_world_size(), local_rank


def run_epoch(model, loader, criterion, optimizer, scaler, device, num_classes,
              train: bool) -> tuple[float, ConfusionMatrix]:
    model.train(train)
    confusion = ConfusionMatrix(num_classes, device=device)
    totals = torch.zeros(2, device=device)  # [summed loss, sample count]
    use_amp = scaler is not None and scaler.is_enabled()

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()   # gradients are all-reduced here
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            totals[0] += loss.detach() * images.size(0)
            totals[1] += images.size(0)
            confusion.update(labels, logits.argmax(1))

    # Each rank processed a different partition. Combine before reporting.
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    confusion.all_reduce()
    return (totals[0] / totals[1].clamp(min=1)).item(), confusion


def main() -> int:
    parser = argparse.ArgumentParser(description="DDP training on Cholec-tinytools")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()

    rank, world_size, local_rank = setup_ddp()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}")

    cfg = config_mod.load(args.config, args.overrides)

    # Rank 0 owns the run directory. The other ranks require the path but write
    # nothing to it.
    run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(cfg)
    if is_main:
        config_mod.snapshot(cfg, run_dir)
    dist.barrier()

    logger = setup_logging(run_dir) if is_main else None

    def log(msg: str) -> None:
        if is_main:
            logger.info(msg)

    # A distinct seed per rank, so that augmentation differs between devices.
    set_seed(cfg["train"]["seed"] + rank, cfg["train"].get("deterministic", False))

    log("=" * 68)
    log(f"run        : {cfg['run']['name']} (DDP)")
    log(f"run dir    : {run_dir}")
    log(f"world size : {world_size} GPUs")
    log(f"batch size : {cfg['train']['batch_size']} per GPU "
        f"-> {cfg['train']['batch_size'] * world_size} effective")
    log("=" * 68)
    for i in range(world_size):
        if i == rank:
            print(f"  rank {rank}: {torch.cuda.get_device_name(local_rank)}", flush=True)
        dist.barrier()

    loaders, classes, info = build_loaders(cfg, distributed=True, rank=rank,
                                           world_size=world_size)
    num_classes = len(classes)
    log(f"splits     : {info['sizes']}  num_workers={info['num_workers']} (per rank)")

    model = build_model(cfg, num_classes).to(device)
    log(f"model      : {cfg['model']['name']}  {count_parameters(model):,} params")
    model = DDP(model, device_ids=[local_rank])

    weights = None
    if cfg["data"].get("class_weights", False):
        base = loaders["train"].dataset
        base = base.dataset if hasattr(base, "dataset") else base
        weights = class_weights(base, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    if cfg["train"]["optimizer"].lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=cfg["train"]["lr"],
                               weight_decay=cfg["train"].get("weight_decay", 0.0))
    else:
        optimizer = optim.SGD(model.parameters(), lr=cfg["train"]["lr"],
                              momentum=cfg["train"].get("momentum", 0.9),
                              weight_decay=cfg["train"].get("weight_decay", 0.0))

    amp_enabled = bool(cfg["train"].get("amp", False))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_metric = 0.0
    epochs = cfg["train"]["epochs"]
    for epoch in range(epochs):
        # Without this call, every epoch reuses the same ordering on every rank.
        for sampler in info["samplers"].values():
            if sampler is not None:
                sampler.set_epoch(epoch)

        t0 = time.time()
        tr_loss, tr_cm = run_epoch(model, loaders["train"], criterion, optimizer,
                                   scaler, device, num_classes, train=True)
        vl_loss, vl_cm = run_epoch(model, loaders["val"], criterion, optimizer,
                                   scaler, device, num_classes, train=False)
        vl_f1 = vl_cm.macro_f1()

        log(f"epoch {epoch + 1:>3}/{epochs}  "
            f"train loss {tr_loss:.4f} acc {tr_cm.accuracy():.3f} f1 {tr_cm.macro_f1():.3f}  |  "
            f"val loss {vl_loss:.4f} acc {vl_cm.accuracy():.3f} f1 {vl_f1:.3f}  "
            f"({time.time() - t0:.1f}s)")

        # Only rank 0 writes. The module attribute unwraps the DDP container, so
        # that the checkpoint loads into a plain ToolNet for single-device use.
        if is_main and vl_f1 > best_metric:
            best_metric = vl_f1
            torch.save({"epoch": epoch + 1, "model": model.module.state_dict(),
                        "optimizer": optimizer.state_dict(), "best_metric": best_metric,
                        "config": cfg}, run_dir / "best.pt")

    te_loss, te_cm = run_epoch(model, loaders["test"], criterion, optimizer,
                               scaler, device, num_classes, train=False)
    if is_main:
        test_summary = te_cm.summary(classes)
        log(f"TEST       : loss {te_loss:.4f}  acc {test_summary['accuracy']:.4f}  "
            f"macro-F1 {test_summary['macro_f1']:.4f}")
        log(format_per_class(test_summary))
        with open(run_dir / "metrics.json", "w") as fh:
            json.dump({
                "run_name": cfg["run"]["name"],
                "description": cfg["run"].get("description", "") + f" [DDP x{world_size}]",
                "classes": classes,
                "best_val_macro_f1": best_metric,
                "test_loss": te_loss,
                "test": test_summary,
                "epochs_completed": epochs,
                "world_size": world_size,
                "config": cfg,
                "provenance": config_mod.provenance(),
            }, fh, indent=2)
        log(f"done       : {run_dir}/metrics.json")

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
