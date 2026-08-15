"""
Aggregate a directory of runs into a single readable table.

    python scripts/collect_results.py
    python scripts/collect_results.py --sort test_macro_f1 --runs-dir runs

The script writes results/results.csv and prints a summary. The CSV file is
small and textual, and should be committed. The checkpoints that produced it are
large and can be regenerated, and should not be.

This step completes the cycle. Without it there are forty run directories and an
imprecise recollection of which configuration performed best.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

COLUMNS = [
    "run_name", "description", "test_acc", "test_macro_f1", "best_val_macro_f1",
    "scissor_f1", "clipper_f1", "grasper_f1", "hook_f1",
    "epochs", "batch_size", "lr", "optimizer", "class_weights", "augment",
    "git_commit", "git_dirty", "slurm_job_id", "node", "run_dir",
]


def summarise(metrics_path: Path) -> dict | None:
    try:
        with open(metrics_path) as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  skipping {metrics_path}: {exc}", file=sys.stderr)
        return None

    cfg = data.get("config", {})
    prov = data.get("provenance", {})
    test = data.get("test", {})
    per_class = test.get("per_class", {})
    aug = cfg.get("data", {}).get("augment", {}) or {}

    augment_on = any([
        aug.get("horizontal_flip"), aug.get("rotation_degrees"), aug.get("color_jitter"),
    ])

    row = {
        "run_name": data.get("run_name", ""),
        "description": data.get("description", ""),
        "test_acc": round(test.get("accuracy", 0.0), 4),
        "test_macro_f1": round(test.get("macro_f1", 0.0), 4),
        "best_val_macro_f1": round(data.get("best_val_macro_f1", 0.0), 4),
        "epochs": data.get("epochs_completed", ""),
        "batch_size": cfg.get("train", {}).get("batch_size", ""),
        "lr": cfg.get("train", {}).get("lr", ""),
        "optimizer": cfg.get("train", {}).get("optimizer", ""),
        "class_weights": cfg.get("data", {}).get("class_weights", ""),
        "augment": augment_on,
        "git_commit": (prov.get("git_commit") or "")[:8],
        "git_dirty": prov.get("git_dirty", ""),
        "slurm_job_id": prov.get("slurm_job_id") or "local",
        "node": prov.get("hostname", ""),
        "run_dir": metrics_path.parent.name,
    }
    for cls in ("scissor", "clipper", "grasper", "hook"):
        row[f"{cls}_f1"] = round(per_class.get(cls, {}).get("f1", 0.0), 4)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect run metrics into one CSV")
    parser.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "results.csv"))
    parser.add_argument("--sort", default="test_macro_f1",
                        help="column to sort by, descending")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_dir():
        print(f"No runs directory at {runs_dir}. There is nothing to collect.",
              file=sys.stderr)
        return 1

    rows = []
    for metrics_path in sorted(runs_dir.glob("*/metrics.json")):
        row = summarise(metrics_path)
        if row:
            rows.append(row)

    if not rows:
        print(f"No metrics.json found under {runs_dir}. Has anything finished?",
              file=sys.stderr)
        return 1

    rows.sort(key=lambda r: r.get(args.sort, 0), reverse=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # A console summary containing the columns that determine the outcome.
    print(f"\n{len(rows)} run(s) -> {out_path}\n")
    header = f"{'run':<24} {'test acc':>9} {'macro-F1':>9} {'scissor F1':>11}  {'commit':<9} weights/aug"
    print(header)
    print("-" * len(header))
    for r in rows:
        flags = []
        if r["class_weights"] is True:
            flags.append("weights")
        if r["augment"] is True:
            flags.append("augment")
        print(f"{r['run_name']:<24} {r['test_acc']:>9.4f} {r['test_macro_f1']:>9.4f} "
              f"{r['scissor_f1']:>11.4f}  {r['git_commit'] or '-':<9} "
              f"{', '.join(flags) or 'none'}"
              + ("  [DIRTY]" if r["git_dirty"] is True else ""))

    print("\nNote: order by macro-F1 rather than accuracy. Accuracy conceals the "
          "scissor class.")
    if any(r["git_dirty"] is True for r in rows):
        print("WARNING: some runs originate from an uncommitted working tree. Their")
        print("         commit hash does not describe the code that produced them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
