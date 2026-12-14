"""CUT — Contrastive Unpaired Translation (Park, Efros, Zhang & Zhu, ECCV 2020), for one-channel X-rays.

One generator G maps a target-site image into the style of the training site. Two losses:

* adversarial (least squares, PatchGAN discriminator): G(x) must look like a training-site image,
  patch by patch — intensities, contrast, texture, noise;
* PatchNCE: a patch of G(x) must be recognisable as the patch of x at the same location among other
  patches of x, in the features of G's own encoder at several depths. This is what keeps the
  content: a patch over the right lung must stay a patch over the right lung.

The identity term of the paper (PatchNCE between y and G(y) for training-site images y) is kept:
it stops G from changing images that are already in the target style.

Architecture follows the reference implementation (ResNet generator with 9 blocks, 70x70
PatchGAN, 256 sampled patches, temperature 0.07, nce layers at the input, after the first
convolution, after both downsamplings and in the middle of the residual blocks). Images are
mapped from [0, 1] to [-1, 1] and back. No horizontal flips anywhere: the heart is on the left.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_weights(module: nn.Module, gain: float = 0.02) -> None:
    """N(0, 0.02) for convolutions and linear layers, as in the reference implementation."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d | nn.ConvTranspose2d | nn.Linear):
            nn.init.normal_(m.weight, 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3),
            nn.InstanceNorm2d(ch),
        )

    def forward(self, x):
        return x + self.body(x)


class Generator(nn.Module):
    """ResNet generator; `encode` returns the features PatchNCE compares, `forward` the image."""

    def __init__(self, channels: int = 1, ngf: int = 64, n_blocks: int = 9):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(channels, ngf, 7),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
        ]
        for mult in (1, 2):  # two stride-2 downsamplings
            layers += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, 3, stride=2, padding=1),
                nn.InstanceNorm2d(ngf * mult * 2),
                nn.ReLU(inplace=True),
            ]
        layers += [ResBlock(ngf * 4) for _ in range(n_blocks)]
        for mult in (4, 2):
            layers += [
                nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(ngf * mult // 2),
                nn.ReLU(inplace=True),
            ]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, channels, 7), nn.Tanh()]
        self.model = nn.Sequential(*layers)
        # input, after the first conv block, after each downsampling, middle residual block
        self.nce_layers = (0, 4, 7, 10, 10 + n_blocks // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats, h = [], x
        if 0 in self.nce_layers:
            feats.append(h)
        for i, layer in enumerate(self.model, start=1):
            h = layer(h)
            if i in self.nce_layers:
                feats.append(h)
            if i >= self.nce_layers[-1]:
                break
        return feats


class Discriminator(nn.Module):
    """70x70 PatchGAN: one real/fake score per overlapping patch."""

    def __init__(self, channels: int = 1, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(channels, ndf, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2**n, 8)
            stride = 2 if n < n_layers else 1
            layers += [
                nn.Conv2d(ndf * prev, ndf * mult, 4, stride, 1),
                nn.InstanceNorm2d(ndf * mult),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        layers += [nn.Conv2d(ndf * mult, 1, 4, 1, 1)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class PatchSampler(nn.Module):
    """Samples the same patch locations from query and key features and projects them (2-layer MLP).

    The MLPs are built on the first call, when the channel counts are known; call it once on a
    dummy batch before handing its parameters to an optimizer.
    """

    def __init__(self, n_patches: int = 256, dim: int = 256):
        super().__init__()
        self.n_patches = n_patches
        self.dim = dim
        self.mlps = nn.ModuleList()

    def build(self, feats: list[torch.Tensor]) -> None:
        for f in feats:
            mlp = nn.Sequential(
                nn.Linear(f.shape[1], self.dim), nn.ReLU(inplace=True), nn.Linear(self.dim, self.dim)
            )
            init_weights(mlp)
            self.mlps.append(mlp.to(f.device))

    def forward(
        self, feats: list[torch.Tensor], patch_ids: list[torch.Tensor] | None = None
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if not self.mlps:
            self.build(feats)
        out, ids = [], []
        for k, f in enumerate(feats):
            b, c, h, w = f.shape
            flat = f.permute(0, 2, 3, 1).reshape(b, h * w, c)
            if patch_ids is None:
                idx = torch.randperm(h * w, device=f.device)[: min(self.n_patches, h * w)]
            else:
                idx = patch_ids[k]
            x = self.mlps[k](flat[:, idx, :])  # [b, n, dim]
            out.append(F.normalize(x, dim=-1))
            ids.append(idx)
        return out, ids


def patch_nce(q: torch.Tensor, k: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """InfoNCE over patches of one image: the positive is the key at the same location.

    q, k: [b, n, d], L2-normalized; k is detached by the caller. Negatives are the other n-1
    patches of the same image (the reference implementation's default), not other images.
    """
    b, n, _ = q.shape
    logits = torch.bmm(q, k.detach().transpose(1, 2)) / tau  # [b, n, n]; diagonal = positives
    target = torch.arange(n, device=q.device).expand(b, n)
    return F.cross_entropy(logits.reshape(b * n, n), target.reshape(-1))


def nce_loss(gen: Generator, sampler: PatchSampler, src: torch.Tensor, out: torch.Tensor, tau: float = 0.07):
    """PatchNCE between an input and its translation, averaged over the nce layers."""
    feat_k = gen.encode(src)
    feat_q = gen.encode(out)
    k, ids = sampler(feat_k)
    q, _ = sampler(feat_q, ids)
    return sum(patch_nce(qi, ki, tau) for qi, ki in zip(q, k, strict=True)) / len(q)


def to_gan(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0


def from_gan(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)
