"""BinSight models: hierarchical CNN (primary), plain CNN (ablation), ResNet-18 baseline."""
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
    """Shared from-scratch CNN trunk used by hierarchical and plain ablations."""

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


class HierarchicalBinCNN(nn.Module):
    """Primary model: material head + rule prior + residual bin correction."""

    def __init__(self, num_bins=3, num_materials=7, dropout=0.3, channels=(32, 64, 128, 256)):
        super().__init__()
        self.backbone = ConvBackbone(channels=channels, dropout=dropout)
        d = self.backbone.out_dim
        self.material_head = nn.Linear(d, num_materials)
        self.correction_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d // 2, num_bins),
        )
        self.rule_logits = nn.Parameter(DEFAULT_RULE.clone())
        self.num_bins = num_bins
        self.num_materials = num_materials

    def forward(self, x):
        h = self.backbone(x)
        mat_logits = self.material_head(h)
        mat_probs = F.softmax(mat_logits, dim=1)
        rule = F.softmax(self.rule_logits, dim=1)
        prior = mat_probs @ rule
        correction = self.correction_head(h)
        bin_logits = torch.log(prior.clamp_min(1e-6)) + correction
        return bin_logits, mat_logits


class PlainBinCNN(nn.Module):
    """Ablation: same CNN trunk, but a direct bin head (no rule matrix).

    Still has a material head so the multi-task loss matches the primary model;
    only the hierarchical rule path is removed.
    """

    def __init__(self, num_bins=3, num_materials=7, dropout=0.3, channels=(32, 64, 128, 256)):
        super().__init__()
        self.backbone = ConvBackbone(channels=channels, dropout=dropout)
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


def build_model(name: str) -> nn.Module:
    if name in ("hierarchical", "hier"):
        return HierarchicalBinCNN()
    if name in ("plain", "ablation"):
        return PlainBinCNN()
    if name == "resnet18":
        return ResNet18Baseline()
    raise ValueError(name)


if __name__ == "__main__":
    for n in ("hierarchical", "plain", "resnet18"):
        m = build_model(n)
        x = torch.randn(2, 3, 224, 224)
        b, mat = m(x)
        print(n, "params", count_parameters(m), "bin", tuple(b.shape), "mat", tuple(mat.shape))
