"""Pick a real cleaned image, run the best hierarchical model, save Figure-1 style demo.

Usage:
  python scripts/predict_demo.py
  python scripts/predict_demo.py --ckpt results/final/hierarchical_best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import BIN_CLASSES, EVAL_TRANSFORM, MATERIAL_CLASSES  # noqa: E402
from models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/final/hierarchical_best.pt")
    ap.add_argument("--fallback-ckpt", default="results/hierarchical_best.pt")
    ap.add_argument("--out", default="results/final/demo_input_output.png")
    args = ap.parse_args()

    ckpt_path = ROOT / args.ckpt
    if not ckpt_path.exists():
        ckpt_path = ROOT / args.fallback_ckpt
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = build_model(ckpt.get("name", "hierarchical"), **ckpt.get("config", {})).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    df = pd.read_csv(ROOT / "data/processed/manifest.csv")
    # Prefer a Green example from test so the figure shows a non-trivial case.
    cand = df[(df["split"] == "test") & (df["bin"] == "green")]
    if cand.empty:
        cand = df[df["split"] == "test"]
    row = cand.sample(1, random_state=7).iloc[0]
    img_path = ROOT / "data/processed" / row["path"]
    img = Image.open(img_path).convert("RGB")
    x = EVAL_TRANSFORM(img).unsqueeze(0).to(device)
    with torch.no_grad():
        bin_logits, mat_logits = model(x)
        bin_p = bin_logits.softmax(1)[0]
        mat_p = mat_logits.softmax(1)[0]
        pred_bin = BIN_CLASSES[int(bin_p.argmax())]
        pred_mat = MATERIAL_CLASSES[int(mat_p.argmax())]
        bin_conf = float(bin_p.max())
        mat_conf = float(mat_p.max())

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ax[0].imshow(img)
    ax[0].set_title("Input photo", fontsize=10)
    ax[0].axis("off")
    ax[1].axis("off")
    ax[1].text(
        0.05,
        0.55,
        f"Predicted bin: {pred_bin.upper()}  ({bin_conf:.2f})\n"
        f"Predicted material: {pred_mat}  ({mat_conf:.2f})\n"
        f"True bin / material: {row['bin']} / {row['material']}\n"
        f"Source: {row['source']}",
        fontsize=11,
        va="center",
        family="monospace",
    )
    ax[1].set_title("Model output", fontsize=10)
    fig.suptitle("BinSight demo: one photo → bin + material", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)

    meta = {
        "image": str(img_path.relative_to(ROOT)),
        "pred_bin": pred_bin,
        "pred_material": pred_mat,
        "bin_confidence": bin_conf,
        "material_confidence": mat_conf,
        "true_bin": row["bin"],
        "true_material": row["material"],
        "source": row["source"],
        "ckpt": str(ckpt_path.relative_to(ROOT)),
    }
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
