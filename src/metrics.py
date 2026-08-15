"""
Metrics appropriate to an imbalanced dataset.

Plain accuracy is misleading on the Cholec-tinytools training split. The grasper
and hook classes together constitute 69 per cent of the images, so a model that
never predicts the scissor class can still report a figure that appears
satisfactory. Macro-F1 averages the per-class F1 scores, so that the scissor
class, with 130 images, contributes exactly as much as the grasper class, with
417, and a model that neglects it is penalised accordingly.

The implementation derives all quantities from the confusion matrix using torch
alone, so that the demonstration introduces no scikit-learn dependency on the
cluster.
"""
from __future__ import annotations

import torch


class ConfusionMatrix:
    """Accumulate predictions across batches and compute the metrics at the end."""

    def __init__(self, num_classes: int, device: torch.device | None = None):
        self.num_classes = num_classes
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.long,
                               device=device or "cpu")

    def update(self, targets: torch.Tensor, preds: torch.Tensor) -> None:
        t = targets.detach().flatten().to(self.mat.device)
        p = preds.detach().flatten().to(self.mat.device)
        # rows correspond to the ground truth, columns to the prediction
        idx = t * self.num_classes + p
        self.mat += torch.bincount(
            idx, minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

    def all_reduce(self) -> None:
        """Sum the matrix across ranks so that rank 0 observes global totals."""
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.mat, op=dist.ReduceOp.SUM)

    # ── Derived numbers ───────────────────────────────────────────────────────

    @property
    def total(self) -> int:
        return int(self.mat.sum().item())

    def accuracy(self) -> float:
        if self.total == 0:
            return 0.0
        return float(self.mat.diag().sum().item()) / self.total

    def per_class(self) -> dict[str, list[float]]:
        mat = self.mat.double()
        tp = mat.diag()
        support = mat.sum(dim=1)          # the true count for each class
        predicted = mat.sum(dim=0)        # the predicted count for each class

        precision = torch.where(predicted > 0, tp / predicted, torch.zeros_like(tp))
        recall = torch.where(support > 0, tp / support, torch.zeros_like(tp))
        denom = precision + recall
        f1 = torch.where(denom > 0, 2 * precision * recall / denom, torch.zeros_like(tp))

        return {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.long().tolist(),
        }

    def macro_f1(self) -> float:
        """The unweighted mean of the per-class F1 scores, over classes present."""
        per = self.per_class()
        present = [f for f, s in zip(per["f1"], per["support"]) if s > 0]
        return float(sum(present) / len(present)) if present else 0.0

    def summary(self, class_names: list[str]) -> dict:
        per = self.per_class()
        return {
            "accuracy": self.accuracy(),
            "macro_f1": self.macro_f1(),
            "per_class": {
                name: {
                    "precision": per["precision"][i],
                    "recall": per["recall"][i],
                    "f1": per["f1"][i],
                    "support": per["support"][i],
                }
                for i, name in enumerate(class_names)
            },
            "confusion_matrix": self.mat.tolist(),
        }


def format_per_class(summary: dict) -> str:
    """A compact table for inclusion in the Slurm output file."""
    rows = ["    class      prec    rec     f1     n"]
    for name, m in summary["per_class"].items():
        rows.append(
            f"    {name:<10} {m['precision']:.3f}  {m['recall']:.3f}  "
            f"{m['f1']:.3f}  {m['support']:>4}"
        )
    return "\n".join(rows)
