"""Unlearning the acquisition site from the features (Dinsdale, Jenkinson & Namburete, NeuroImage 2021).

The classifier is split into a feature extractor and its label head; a small domain head tries to
tell the training source from an unlabelled target source by the same features. Each step:

1. task: masked BCE on the labelled source batch, plus `beta` x confusion loss on source and
   target features — the confusion loss is the cross-entropy between the domain head's output and
   the uniform distribution, so it is minimal when the head cannot tell the sites apart;
2. domain: the domain head alone learns to separate the sites again, on detached features.

Dinsdale et al. alternate three optimizers (task, domain, confusion) on separate passes; one pass
with the task and confusion terms summed is the same objective for the extractor at a third of the
cost, and the domain head still never sees gradients of the confusion loss. Unlike the gradient
reversal of DANN (Ganin et al., JMLR 2016), the confusion loss pushes the domain head towards
"don't know" rather than towards the wrong answer, which is what keeps it stable.

During the first `warmup_epochs` the confusion term is off, so the domain head learns to separate
the sites before the extractor is asked to fool it (the paper pretrains both before unlearning).

Source and target images go through the network in one batch, so BatchNorm statistics are taken
over both sites: like the domain head itself, this is part of what the method gets from seeing
target images, and it is stated as such in the comparison.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from medharm.train.engine import masked_bce


class DomainHead(nn.Module):
    """Two-way site classifier on pooled features (the paper uses a small fully connected head)."""

    def __init__(self, n_features: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats)


def confusion_loss(domain_logits: torch.Tensor) -> torch.Tensor:
    """Cross-entropy to the uniform distribution over sites: log(2) at its minimum, for two sites."""
    return -F.log_softmax(domain_logits, dim=1).mean()


def features_and_logits(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pooled features and label logits of a timm classifier in one forward pass."""
    feats = model.forward_head(model.forward_features(x), pre_logits=True)
    return feats, model.get_classifier()(feats)


def cycle(loader: DataLoader, sampler, start_epoch: int) -> Iterator:
    """Endless iteration over a loader whose EpochSampler advances by one epoch per pass."""
    epoch = start_epoch
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def train_one_epoch_unlearn(
    model: nn.Module,
    domain_head: DomainHead,
    source_loader: DataLoader,
    target_batches: Iterator,
    opt_model: torch.optim.Optimizer,
    opt_domain: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
) -> dict[str, float]:
    """One pass over the labelled source; target images are drawn alongside, labels unused.

    Returns mean task loss, mean confusion loss, and the domain head's accuracy on the batches it
    was trained on — 0.5 means the features no longer tell the sites apart.
    """
    model.train()
    domain_head.train()
    sums = {"loss": 0.0, "confusion": 0.0, "domain_acc": 0.0}
    n = 0
    for x_src, y_src in source_loader:
        x_tgt, _ = next(target_batches)
        x_src, y_src = x_src.to(device, non_blocking=True), y_src.to(device, non_blocking=True)
        x_tgt = x_tgt.to(device, non_blocking=True)
        x = torch.cat([x_src, x_tgt])
        site = torch.cat(
            [torch.zeros(len(x_src), dtype=torch.long), torch.ones(len(x_tgt), dtype=torch.long)]
        ).to(device)

        feats, logits = features_and_logits(model, x)
        task = masked_bce(logits[: len(x_src)], y_src)
        conf = confusion_loss(domain_head(feats))
        opt_model.zero_grad(set_to_none=True)
        (task + beta * conf).backward() if beta > 0 else task.backward()
        opt_model.step()  # the domain head is not in this optimizer: it is never trained to be confused

        domain_logits = domain_head(feats.detach())
        dom = F.cross_entropy(domain_logits, site)
        opt_domain.zero_grad(set_to_none=True)
        dom.backward()
        opt_domain.step()

        k = len(x_src)
        sums["loss"] += task.item() * k
        sums["confusion"] += conf.item() * k
        sums["domain_acc"] += (domain_logits.argmax(1) == site).float().mean().item() * k
        n += k
    return {key: v / max(n, 1) for key, v in sums.items()}
