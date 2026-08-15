"""
Cholec-tinytools data loading.

The dataset is an ordinary ImageFolder tree:

    cholec-tinytools/
        train/{clipper,grasper,hook,scissor}/*.png     1200 images
        validation/{...}/*.png                          200 images
        test/{...}/*.png                                599 images

The training split is imbalanced: grasper 417, hook 407, clipper 246, and
scissor 130. For this reason the metrics reported by train.py are macro-averaged
and the option data.class_weights is provided. A model that never predicts the
scissor class still attains approximately 89 per cent plain accuracy, which
appears satisfactory but is not.
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_STATS = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

# The dataset ships a "validation" directory, not "val".
SPLIT_DIRS = {"train": "train", "val": "validation", "test": "test"}


def resolve_data_root(cfg: dict) -> Path:
    """Determine the location of the images.

    The order of precedence is the configuration value, then the environment
    variable CHOLEC_DATA_ROOT, then a path relative to the repository. The
    environment variable is set by the sbatch scripts, so that one configuration
    file serves both a local machine and the cluster without modification.
    """
    root = cfg["data"].get("root") or os.environ.get("CHOLEC_DATA_ROOT")
    if not root:
        root = Path(__file__).resolve().parent.parent.parent / "cholec-tinytools"
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset not found at {root}.\n"
            f"Stage it once on the login node:  bash scripts/get_data.sh\n"
            f"Then direct jobs to it with  export CHOLEC_DATA_ROOT=<path>"
        )
    return root


def build_transforms(cfg: dict) -> dict:
    """Augmentation is applied to the training split only."""
    data_cfg = cfg["data"]
    height, width = data_cfg["image_size"]
    aug = data_cfg.get("augment", {})

    # Resize only if the config asks for something other than the native size.
    resize = [transforms.Resize((height, width))] if (height, width) != (86, 128) else []

    train_ops = list(resize)
    if aug.get("horizontal_flip", False):
        train_ops.append(transforms.RandomHorizontalFlip())
    if aug.get("rotation_degrees", 0):
        train_ops.append(transforms.RandomRotation(aug["rotation_degrees"]))
    if aug.get("color_jitter", 0):
        j = aug["color_jitter"]
        train_ops.append(transforms.ColorJitter(brightness=j, contrast=j, saturation=j))
    train_ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_STATS["mean"], std=IMAGENET_STATS["std"]),
    ]

    eval_ops = resize + [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_STATS["mean"], std=IMAGENET_STATS["std"]),
    ]

    return {
        "train": transforms.Compose(train_ops),
        "val": transforms.Compose(eval_ops),
        "test": transforms.Compose(eval_ops),
    }


def default_num_workers(cfg: dict) -> int:
    """Derive the worker count from the cores actually allocated.

    A fixed value of num_workers=4 leaves twelve cores unused in a job that
    requested sixteen, and causes contention in a job that requested two. The
    variable SLURM_CPUS_PER_TASK is the only accurate source for this value.
    """
    configured = cfg["data"].get("num_workers")
    if configured is not None and configured >= 0:
        return int(configured)
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        # Reserve one core for the main process.
        return max(0, int(slurm_cpus) - 1)
    return 2


def class_weights(dataset: datasets.ImageFolder, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights, normalised to unit mean so that the loss
    remains on a comparable scale."""
    counts = Counter(label for _, label in dataset.samples)
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (num_classes * max(counts.get(i, 0), 1)) for i in range(num_classes)],
        dtype=torch.float32,
    )
    return weights / weights.mean()


def split_counts(dataset: datasets.ImageFolder) -> dict[str, int]:
    counts = Counter(label for _, label in dataset.samples)
    return {dataset.classes[i]: counts.get(i, 0) for i in range(len(dataset.classes))}


def subset_counts(dataset, classes: list[str]) -> dict[str, int]:
    """Class counts for a dataset that may be wrapped in a Subset."""
    if isinstance(dataset, Subset):
        base = dataset.dataset
        counts = Counter(base.samples[i][1] for i in dataset.indices)
    else:
        counts = Counter(label for _, label in dataset.samples)
    return {name: counts.get(i, 0) for i, name in enumerate(classes)}


def build_datasets(cfg: dict) -> tuple[dict[str, datasets.ImageFolder], list[str]]:
    root = resolve_data_root(cfg)
    tfms = build_transforms(cfg)
    out = {}
    for split, dirname in SPLIT_DIRS.items():
        path = root / dirname
        if not path.is_dir():
            raise FileNotFoundError(f"expected split directory {path} (from {root})")
        out[split] = datasets.ImageFolder(root=str(path), transform=tfms[split])
    return out, out["train"].classes


def build_loaders(cfg: dict, distributed: bool = False, rank: int = 0,
                  world_size: int = 1) -> tuple[dict[str, DataLoader], list[str], dict]:
    """Return the loaders, the class names, and a summary used for logging."""
    dsets, classes = build_datasets(cfg)

    limit = cfg["data"].get("limit_samples")
    if limit:
        # Preliminary-check mode: reduce every split so that a defective job
        # fails within seconds rather than after the queue wait and a full epoch.
        #
        # Selection is at a regular interval rather than contiguous. ImageFolder
        # returns samples ordered by class, so range(n) would yield 64 images
        # belonging to the clipper class alone, and a check reporting 100 per
        # cent accuracy on a single-class problem. Even spacing across the split
        # retains all four classes.
        for split in dsets:
            n = min(int(limit), len(dsets[split]))
            step = max(1, len(dsets[split]) // n)
            dsets[split] = Subset(dsets[split], range(0, len(dsets[split]), step)[:n])

    num_workers = default_num_workers(cfg)
    pin = torch.cuda.is_available()

    loaders, samplers = {}, {}
    for split, dset in dsets.items():
        sampler = None
        if distributed:
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(
                dset, num_replicas=world_size, rank=rank, shuffle=(split == "train")
            )
        loaders[split] = DataLoader(
            dset,
            batch_size=cfg["train"]["batch_size"],
            shuffle=(split == "train" and sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=(num_workers > 0),
            drop_last=(split == "train" and len(dset) > cfg["train"]["batch_size"]),
        )
        samplers[split] = sampler

    info = {
        "root": str(resolve_data_root(cfg)),
        "num_workers": num_workers,
        "pin_memory": pin,
        "sizes": {k: len(v) for k, v in dsets.items()},
        # Counts for the data actually in use, which differ from the counts on
        # disk whenever limit_samples is set.
        "train_class_counts": subset_counts(dsets["train"], classes),
        "samplers": samplers,
    }
    return loaders, classes, info
