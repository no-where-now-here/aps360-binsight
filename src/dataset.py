"""PyTorch Dataset over data/processed/manifest.csv (built by scripts/clean_data.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

BIN_CLASSES = ["blue", "green", "garbage"]
MATERIAL_CLASSES = ["cardboard", "paper", "plastic", "metal", "glass", "organic", "other"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# "base": the augmentation used in Progress / first Final run.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# "trivial": TrivialAugment (Muller & Hutter, ICCV 2021) + RandomErasing to mimic TACO-style occlusion.
TRAIN_TRANSFORM_TRIVIAL = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.TrivialAugmentWide(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), value=0),
])

TRAIN_TRANSFORMS = {"base": TRAIN_TRANSFORM, "trivial": TRAIN_TRANSFORM_TRIVIAL}

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

WEIGHT_SCHEMES = ("none", "inv", "sqrt", "cb")


class BinSightDataset(Dataset):
    """Returns (image, bin_index, material_index)."""

    def __init__(self, root="data/processed", split="train", transform=None, cache=False, aug="base"):
        self.root = Path(root)
        df = pd.read_csv(self.root / "manifest.csv")
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform or (TRAIN_TRANSFORMS[aug] if split == "train" else EVAL_TRANSFORM)
        self.bin_idx = self.df["bin"].map(BIN_CLASSES.index).to_numpy()
        self.mat_idx = self.df["material"].map(MATERIAL_CLASSES.index).to_numpy()
        # cache=True: decode every image once and keep it in RAM (~0.9 GB for all splits).
        # Avoids repeated disk reads / JPEG decoding every epoch.
        self.images = None
        if cache:
            self.images = [
                Image.open(self.root / p).convert("RGB").copy() for p in self.df["path"]
            ]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self.images is not None:
            img = self.images[i]
        else:
            img = Image.open(self.root / self.df.at[i, "path"]).convert("RGB")
        return self.transform(img), int(self.bin_idx[i]), int(self.mat_idx[i])

    def class_weights(self, task="bin", scheme="inv"):
        """Class weights for nn.CrossEntropyLoss(weight=...).

        none : all ones (plain ERM)
        inv  : 1/n_c  (Progress / first Final run; very aggressive: garbage:blue ~ 9:1)
        sqrt : 1/sqrt(n_c)  (smoothed; garbage:blue ~ 3:1)
        cb   : class-balanced loss, effective number of samples (Cui et al., CVPR 2019), beta=0.999
        """
        if scheme not in WEIGHT_SCHEMES:
            raise ValueError(scheme)
        idx, n = (self.bin_idx, len(BIN_CLASSES)) if task == "bin" else (self.mat_idx, len(MATERIAL_CLASSES))
        counts = torch.bincount(torch.as_tensor(np.asarray(idx).copy()), minlength=n).float().clamp(min=1)
        if scheme == "none":
            w = torch.ones(n)
        elif scheme == "inv":
            w = counts.sum() / counts
        elif scheme == "sqrt":
            w = (counts.sum() / counts).sqrt()
        else:  # "cb"
            beta = 0.999
            w = (1.0 - beta) / (1.0 - torch.pow(torch.tensor(beta), counts))
        return w / w.mean()
