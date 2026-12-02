"""Evaluate a trained checkpoint on the locked phone held-out set.

Expected layout (either works):
  data/phone_heldout/labels.csv   with columns path,material,bin
  or folders by material under data/phone_heldout/{material}/*.jpg
    (bin inferred from DEFAULT rule if no labels.csv — prefer labels.csv)

Usage:
  python scripts/eval_phone_heldout.py --ckpt results/final/hierarchical_best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import BIN_CLASSES, MATERIAL_CLASSES  # noqa: E402
from models import build_model  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PHONE = ROOT / "data" / "phone_heldout"

# Fallback material -> most-likely bin if labels.csv missing bin column
MAT_TO_BIN = {
    "cardboard": "blue",
    "paper": "blue",
    "plastic": "blue",
    "metal": "blue",
    "glass": "blue",
    "organic": "green",
    "other": "garbage",
}

TF = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_table(phone_root: Path) -> pd.DataFrame:
    csv = phone_root / "labels.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        assert {"path", "material", "bin"} <= set(df.columns)
        df["path"] = df["path"].astype(str)
        return df
    rows = []
    for mat in MATERIAL_CLASSES:
        d = phone_root / mat
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            rows.append(
                {
                    "path": str(p.relative_to(phone_root)).replace("\\", "/"),
                    "material": mat,
                    "bin": MAT_TO_BIN[mat],
                }
            )
    if not rows:
        raise SystemExit(
            f"No phone images found under {phone_root}. "
            "Add photos per material folder and/or labels.csv (see README)."
        )
    return pd.DataFrame(rows)


class PhoneDS(Dataset):
    def __init__(self, root: Path, df: pd.DataFrame):
        self.root = root
        self.df = df.reset_index(drop=True)
        self.bin_to_i = {b: i for i, b in enumerate(BIN_CLASSES)}
        self.mat_to_i = {m: i for i, m in enumerate(MATERIAL_CLASSES)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self.root / r["path"]).convert("RGB")
        x = TF(img)
        yb = self.bin_to_i[str(r["bin"]).lower()]
        ym = self.mat_to_i[str(r["material"]).lower()]
        return x, yb, ym


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "results/final/hierarchical_best.pt")
    ap.add_argument("--phone-root", type=Path, default=PHONE)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    df = load_table(args.phone_root)
    print(f"phone images: {len(df)}  materials:\n{df['material'].value_counts().to_string()}")
    print(f"bins:\n{df['bin'].value_counts().to_string()}")

    ckpt = torch.load(args.ckpt, map_location=DEVICE, weights_only=True)
    name = ckpt.get("name", "hierarchical")
    model = build_model(name, **ckpt.get("config", {})).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    loader = DataLoader(PhoneDS(args.phone_root, df), batch_size=args.batch_size, shuffle=False)
    preds, ys, mats_p, mats_y = [], [], [], []
    for x, yb, ym in loader:
        x = x.to(DEVICE)
        pb, pm = model(x)
        preds.append(pb.argmax(1).cpu())
        ys.append(yb)
        mats_p.append(pm.argmax(1).cpu())
        mats_y.append(ym)
    pred = torch.cat(preds).numpy()
    y = torch.cat(ys).numpy()
    mp = torch.cat(mats_p).numpy()
    my = torch.cat(mats_y).numpy()

    f1s = []
    for c in range(len(BIN_CLASSES)):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1s.append(2 * p * r / (p + r + 1e-8))

    out = {
        "ckpt": str(args.ckpt),
        "n": int(len(df)),
        "bin_acc": float((pred == y).mean()),
        "bin_macro_f1": float(np.mean(f1s)),
        "mat_acc": float((mp == my).mean()),
        "per_bin_acc": {
            BIN_CLASSES[c]: float((pred[y == c] == c).mean()) if (y == c).any() else None
            for c in range(len(BIN_CLASSES))
        },
        "per_material_bin_acc": {
            m: float((pred[my == i] == y[my == i]).mean()) if (my == i).any() else None
            for i, m in enumerate(MATERIAL_CLASSES)
        },
    }
    out_path = ROOT / "results" / "final" / "phone_heldout_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
