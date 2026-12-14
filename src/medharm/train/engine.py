"""Training / evaluation loops and metrics."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from medharm.data.manifest import LABELS


def masked_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """BCE averaged over known labels only (NaN targets are ignored, e.g. CheXpert U-Ignore)."""
    mask = ~torch.isnan(targets)
    loss = F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(targets), reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def train_one_epoch(model, loader: DataLoader, optimizer, device: torch.device) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = masked_bce(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        probs.append(torch.sigmoid(model(x.to(device))).float().cpu())
        targets.append(y)
    return torch.cat(probs).numpy(), torch.cat(targets).numpy()


def auc_report(probs: np.ndarray, targets: np.ndarray, prefix: str) -> dict[str, float]:
    """Per-label AUC and their mean (macro). Labels with one class or no known values are skipped."""
    out = {}
    for j, lab in enumerate(LABELS):
        known = ~np.isnan(targets[:, j])
        y, p = targets[known, j], probs[known, j]
        if len(np.unique(y)) == 2:
            out[f"{prefix}_auc_{lab.lower().replace(' ', '_')}"] = float(roc_auc_score(y, p))
    per_label = list(out.values())
    out[f"{prefix}_auc"] = float(np.mean(per_label)) if per_label else float("nan")
    return out
