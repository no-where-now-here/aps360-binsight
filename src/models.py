"""BinSight models: hierarchical CNN (primary), plain CNN (ablation), ResNet-18 baseline.

Backbone options (all from scratch, no pretrained weights):
  legacy  : 4 x [Conv-BN-ReLU x2 + MaxPool] -> global average pool        (Progress / first Final run)
  flex    : same macro-layout, optionally with
              res=True  residual 1x1 shortcut inside each block
              se=True   Squeeze-and-Excitation channel attention (Hu et al., CVPR 2018)
              pool="avgmax"  concat(global avg pool, global max pool)
Hierarchical head options:
  gate=True  -> bin_logits = log(prior) + g(h) * correction(h), g in (0,1) starts near 0.12
                and the last correction layer is zero-initialised, so training starts from the
                pure material->bin rule prior and the residual is only used when it helps.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from dataset import BIN_CLASSES, MATERIAL_CLASSES

# Soft Toronto prior: rows = material, cols = blue/green/garbage.
DEFAULT_RULE = torch.tensor(
    [
        [4.0, 0.0, 1.0],  # cardboard -> blue
        [3.0, 2.0, 1.0],  # paper -> blue, but green for soiled tissues
        [4.0, 0.0, 1.0],  # plastic -> blue
        [4.0, 0.0, 1.0],  # metal -> blue
        [4.0, 0.0, 1.0],  # glass -> blue
        [0.0, 4.0, 1.0],  # organic -> green
        [0.5, 0.5, 4.0],  # other -> garbage
    ],
    dtype=torch.float32,
)


def _conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ConvBackbone(nn.Module):
    """Legacy from-scratch CNN trunk (kept so older checkpoints still load)."""

    def __init__(self, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.features = nn.Sequential(
            _conv_block(3, c1),
            _conv_block(c1, c2),
            _conv_block(c2, c3),
            _conv_block(c3, c4),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = c4

    def forward(self, x):
        h = self.gap(self.features(x)).flatten(1)
        return self.dropout(h)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: re-weights channels using global context."""

    def __init__(self, c, reduction=8):
        super().__init__()
        hidden = max(c // reduction, 8)
        self.fc1 = nn.Linear(c, hidden)
        self.fc2 = nn.Linear(hidden, c)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s[:, :, None, None]


class FlexBlock(nn.Module):
    def __init__(self, cin, cout, res=True, se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout) if se else None
        self.shortcut = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)) if res else None
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        return self.pool(F.relu(out, inplace=True))


class FlexBackbone(nn.Module):
    """Residual / SE / dual-pooling variant of the same 4-stage trunk (still from scratch)."""

    def __init__(self, channels=(32, 64, 128, 256), dropout=0.3, res=True, se=True, pool="avgmax"):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.features = nn.Sequential(
            FlexBlock(3, c1, res, se),
            FlexBlock(c1, c2, res, se),
            FlexBlock(c2, c3, res, se),
            FlexBlock(c3, c4, res, se),
        )
        self.pool_mode = pool
        self.dropout = nn.Dropout(dropout)
        self.out_dim = c4 * (2 if pool == "avgmax" else 1)

    def forward(self, x):
        f = self.features(x)
        h = f.mean(dim=(2, 3))
        if self.pool_mode == "avgmax":
            h = torch.cat([h, f.amax(dim=(2, 3))], dim=1)
        return self.dropout(h)


def make_backbone(res=False, se=False, pool="avg", dropout=0.3, channels=(32, 64, 128, 256)):
    if not res and not se and pool == "avg":
        return ConvBackbone(channels=channels, dropout=dropout)
    return FlexBackbone(channels=channels, dropout=dropout, res=res, se=se, pool=pool)


class HierarchicalBinCNN(nn.Module):
    """Primary model: material head + rule prior + (optionally gated) residual bin correction."""

    def __init__(self, num_bins=3, num_materials=7, dropout=0.3, channels=(32, 64, 128, 256),
                 res=False, se=False, pool="avg", gate=False):
        super().__init__()
        self.backbone = make_backbone(res, se, pool, dropout, channels)
        d = self.backbone.out_dim
        self.material_head = nn.Linear(d, num_materials)
        self.correction_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d // 2, num_bins),
        )
        self.rule_logits = nn.Parameter(DEFAULT_RULE.clone())
        self.gate = None
        if gate:
            # Start almost at the pure rule prior: residual scale ~0.12 and zero-init last layer.
            self.gate = nn.Linear(d, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -2.0)
            nn.init.zeros_(self.correction_head[-1].weight)
            nn.init.zeros_(self.correction_head[-1].bias)
        self.num_bins = num_bins
        self.num_materials = num_materials
        self.last_corr = None
        self.last_log_prior = None

    def forward(self, x):
        h = self.backbone(x)
        mat_logits = self.material_head(h)
        mat_probs = F.softmax(mat_logits.float(), dim=1)
        rule = F.softmax(self.rule_logits, dim=1)
        log_prior = torch.log((mat_probs @ rule).clamp_min(1e-6))
        correction = self.correction_head(h).float()
        if self.gate is not None:
            correction = torch.sigmoid(self.gate(h).float()) * correction
        self.last_corr = correction
        self.last_log_prior = log_prior.detach()
        return log_prior + correction, mat_logits

    def aux_loss(self):
        """Mean squared residual: regularises the correction so it only overrides the prior when needed."""
        if self.last_corr is None:
            return torch.zeros(())
        return (self.last_corr ** 2).mean()


class PlainBinCNN(nn.Module):
    """Ablation: same CNN trunk, but a direct bin head (no rule matrix).

    Still has a material head so the multi-task loss matches the primary model;
    only the hierarchical rule path is removed.
    """

    def __init__(self, num_bins=3, num_materials=7, dropout=0.3, channels=(32, 64, 128, 256),
                 res=False, se=False, pool="avg", gate=False):
        super().__init__()
        self.backbone = make_backbone(res, se, pool, dropout, channels)
        d = self.backbone.out_dim
        self.bin_head = nn.Linear(d, num_bins)
        self.material_head = nn.Linear(d, num_materials)

    def forward(self, x):
        h = self.backbone(x)
        return self.bin_head(h), self.material_head(h)


class ResNet18Baseline(nn.Module):
    """ImageNet-pretrained ResNet-18 with shared FC and two heads (strong baseline)."""

    def __init__(self, num_bins=3, num_materials=7, dropout=0.3):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.shared = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.bin_head = nn.Linear(256, num_bins)
        self.material_head = nn.Linear(256, num_materials)

    def forward(self, x):
        h = self.shared(self.backbone(x))
        return self.bin_head(h), self.material_head(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, **kw) -> nn.Module:
    """kw (hierarchical/plain only): res, se, pool ('avg'|'avgmax'), gate."""
    if name in ("hierarchical", "hier"):
        return HierarchicalBinCNN(**kw)
    if name in ("plain", "ablation"):
        return PlainBinCNN(**kw)
    if name == "resnet18":
        return ResNet18Baseline()
    raise ValueError(name)


if __name__ == "__main__":
    configs = [
        ("hierarchical", {}),
        ("plain", {}),
        ("hierarchical", dict(res=True, se=True, pool="avgmax", gate=True)),
        ("plain", dict(res=True, se=True, pool="avgmax")),
        ("resnet18", {}),
    ]
    for n, kw in configs:
        m = build_model(n, **kw)
        x = torch.randn(2, 3, 224, 224)
        b, mat = m(x)
        print(n, kw, "params", count_parameters(m), "bin", tuple(b.shape), "mat", tuple(mat.shape))
