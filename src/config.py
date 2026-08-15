"""
Config loading for the surgical tool classifier.

A single mechanism with three layers:

    base.yaml   <   experiment.yaml   <   --set key=value

The file base.yaml defines every parameter together with a working default. An
experiment file overrides only those parameters it actually changes, so that the
difference between two experiment files constitutes the definition of the
experiment. The --set option is intended for temporary adjustments that are not
to be retained, such as a preliminary check.

Every run writes its fully resolved configuration back to the run directory,
together with the commit from which it was produced. That record is what makes a
reported figure reproducible some months later.
"""
from __future__ import annotations

import copy
import os
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


# ── Merging ───────────────────────────────────────────────────────────────────

def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into `base`, mutating neither argument.

    Nested mappings are merged key by key. All other values, including lists,
    are replaced in their entirety. This is deliberate, since a partially merged
    list of augmentations is almost never the intended result.
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce(text: str) -> Any:
    """Convert a command-line string to an appropriate type, using the scalar
    rules of YAML.

    Accordingly `--set train.lr=1e-3` yields a floating-point number,
    `--set data.augment=false` yields a boolean, and `--set run.name=exp009`
    remains a string.
    """
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply overrides of the form `dotted.key=value` to a configuration.

    An error is raised for any key that does not already exist. This is
    deliberate. A mistyped option such as `--set train.epoch=50`, in which the
    final letter is missing, would otherwise be ignored without comment, and a
    two-day job would run at the default number of epochs.
    """
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        node = out
        for key in keys[:-1]:
            if key not in node or not isinstance(node[key], dict):
                raise KeyError(f"--set {dotted}: no such config section {key!r}")
            node = node[key]
        if keys[-1] not in node:
            raise KeyError(
                f"--set {dotted}: no such key. Add it to configs/base.yaml first "
                f"so it has a documented default."
            )
        node[keys[-1]] = _coerce(raw)
    return out


# ── Provenance ────────────────────────────────────────────────────────────────

def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def provenance() -> dict:
    """The information required to establish the origin of a reported figure."""
    commit = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain")
    return {
        "git_commit": commit,
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # An uncommitted working tree means the hash does not describe the code that ran.
        "git_dirty": bool(dirty) if dirty is not None else None,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "slurm_nodelist": os.environ.get("SLURM_NODELIST"),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


# ── Public entry point ────────────────────────────────────────────────────────

REQUIRED_SECTIONS = ("run", "data", "model", "train")


def validate(cfg: dict) -> None:
    """Inexpensive structural checks, applied by CI to every file in configs/."""
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"config is missing required section(s): {missing}")
    if not cfg["run"].get("name"):
        raise ValueError("run.name must be set (it names the run directory)")
    if cfg["train"]["epochs"] < 1:
        raise ValueError("train.epochs must be >= 1")
    if cfg["train"]["batch_size"] < 1:
        raise ValueError("train.batch_size must be >= 1")
    size = cfg["data"]["image_size"]
    if not (isinstance(size, list) and len(size) == 2):
        raise ValueError("data.image_size must be [height, width]")


def load(config_path: str | Path, overrides: list[str] | None = None,
         base_path: str | Path | None = None) -> dict:
    """Merge base.yaml, the experiment file, and any overrides, then validate."""
    base_path = Path(base_path) if base_path else REPO_ROOT / "configs" / "base.yaml"
    with open(base_path) as fh:
        cfg = yaml.safe_load(fh) or {}

    config_path = Path(config_path)
    if config_path.resolve() != base_path.resolve():
        with open(config_path) as fh:
            experiment = yaml.safe_load(fh) or {}
        cfg = deep_merge(cfg, experiment)

    if overrides:
        cfg = apply_overrides(cfg, overrides)

    validate(cfg)
    return cfg


def snapshot(cfg: dict, run_dir: Path) -> None:
    """Write the resolved configuration and its provenance to the run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"config": cfg, "provenance": provenance()}
    with open(run_dir / "config.yaml", "w") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, default_flow_style=False)
