"""Final-stage GPU training: hierarchical / plain ablation / optional resnet.

Designed for the local RTX 5050 (or any CUDA GPU).

Examples:
  python scripts/train_final.py --model hierarchical --epochs 40 --warmup-material 5
  python scripts/train_final.py --model plain --epochs 40 --warmup-material 5
  python scripts/train_final.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import BIN_CLASSES, BinSightDataset  # noqa: E402
from models import build_model, count_parameters  # noqa: E402

OUT = ROOT / "results" / "final"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


@torch.no_grad()
def evaluate(model, loader, ce_bin, ce_mat, lam):
    model.eval()
    tot_loss = tot_bin = tot_mat = n = 0
    preds, ys = [], []
    for x, yb, ym in loader:
        x, yb, ym = x.to(DEVICE), yb.to(DEVICE), ym.to(DEVICE)
        pb, pm = model(x)
        loss = ce_bin(pb, yb) + lam * ce_mat(pm, ym)
        bs = x.size(0)
        tot_loss += loss.item() * bs
        tot_bin += accuracy(pb, yb) * bs
        tot_mat += accuracy(pm, ym) * bs
        n += bs
        preds.append(pb.argmax(1).cpu())
        ys.append(yb.cpu())
    pred = torch.cat(preds).numpy()
    y = torch.cat(ys).numpy()
    f1s = []
    for c in range(len(BIN_CLASSES)):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1s.append(2 * p * r / (p + r + 1e-8))
    return {
        "loss": tot_loss / max(n, 1),
        "bin_acc": tot_bin / max(n, 1),
        "mat_acc": tot_mat / max(n, 1),
        "bin_macro_f1": float(np.mean(f1s)),
        "pred": pred,
        "y": y,
    }


def train_one(name, epochs, batch_size, lam, lr, warmup_material, patience):
    OUT.mkdir(parents=True, exist_ok=True)
    train_ds = BinSightDataset(ROOT / "data/processed", "train")
    val_ds = BinSightDataset(ROOT / "data/processed", "val")
    test_ds = BinSightDataset(ROOT / "data/processed", "test")
    # Windows: start_method is spawn; 2 workers usually faster than 0 without hanging.
    nw = 2 if DEVICE.type == "cuda" else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=nw,
        pin_memory=DEVICE.type == "cuda", persistent_workers=nw > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, persistent_workers=nw > 0)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=nw, persistent_workers=nw > 0)

    model = build_model(name).to(DEVICE)
    n_params = count_parameters(model)
    print(f"[{name}] device={DEVICE} params={n_params:,} epochs={epochs} warmup_mat={warmup_material}")

    ce_bin = nn.CrossEntropyLoss(weight=train_ds.class_weights("bin").to(DEVICE))
    ce_mat = nn.CrossEntropyLoss(weight=train_ds.class_weights("material").to(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = []
    best = {"bin_macro_f1": -1.0}
    best_path = OUT / f"{name}_best.pt"
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        # Warm up material head first: emphasize material loss early so the rule prior has a signal.
        cur_lam = 1.5 if epoch <= warmup_material else lam
        run_loss = run_bin = run_mat = run_n = 0
        for x, yb, ym in tqdm(train_loader, desc=f"{name} ep{epoch}", leave=False):
            x, yb, ym = x.to(DEVICE, non_blocking=True), yb.to(DEVICE), ym.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            pb, pm = model(x)
            loss = ce_bin(pb, yb) + cur_lam * ce_mat(pm, ym)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            bs = x.size(0)
            run_loss += loss.item() * bs
            run_bin += accuracy(pb.detach(), yb) * bs
            run_mat += accuracy(pm.detach(), ym) * bs
            run_n += bs
        sched.step()
        val = evaluate(model, val_loader, ce_bin, ce_mat, lam)
        row = {
            "epoch": epoch,
            "lam": cur_lam,
            "train_loss": run_loss / run_n,
            "train_bin_acc": run_bin / run_n,
            "train_mat_acc": run_mat / run_n,
            "val_loss": val["loss"],
            "val_bin_acc": val["bin_acc"],
            "val_mat_acc": val["mat_acc"],
            "val_bin_macro_f1": val["bin_macro_f1"],
        }
        history.append(row)
        print(
            f"[{name}] ep{epoch:02d} train_bin={row['train_bin_acc']:.3f} "
            f"train_mat={row['train_mat_acc']:.3f} val_bin={row['val_bin_acc']:.3f} "
            f"val_mat={row['val_mat_acc']:.3f} f1={row['val_bin_macro_f1']:.3f}"
        )
        if val["bin_macro_f1"] > best["bin_macro_f1"]:
            best = {**val, "epoch": epoch}
            torch.save({"model": model.state_dict(), "epoch": epoch, "name": name}, best_path)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{name}] early stop at epoch {epoch}")
                break

    ckpt = torch.load(best_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, test_loader, ce_bin, ce_mat, lam)
    manifest = pd.read_csv(ROOT / "data/processed/manifest.csv")
    tm = manifest[manifest["split"] == "test"].reset_index(drop=True)
    tm["pred"] = test["pred"]
    tm["y"] = test["y"]
    per = tm.assign(ok=lambda d: d.pred == d.y).groupby("source").ok.mean().to_dict()

    hist = pd.DataFrame(history)
    hist.to_csv(OUT / f"{name}_history.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(hist["epoch"], hist["train_loss"], label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], label="val")
    ax[0].set_title(f"{name} loss")
    ax[0].legend()
    ax[1].plot(hist["epoch"], hist["train_bin_acc"], label="train bin")
    ax[1].plot(hist["epoch"], hist["val_bin_acc"], label="val bin")
    ax[1].plot(hist["epoch"], hist["val_mat_acc"], label="val mat")
    ax[1].set_title(f"{name} accuracy")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    cidx = np.where(test["pred"] == test["y"])[0][:8]
    widx = np.where(test["pred"] != test["y"])[0][:8]
    for row_i, idxs in ((0, cidx), (1, widx)):
        for j, i in enumerate(idxs):
            axes[row_i, j].imshow(plt.imread(ROOT / "data/processed" / tm.at[int(i), "path"]))
            axes[row_i, j].axis("off")
            axes[row_i, j].set_title(
                f"P:{BIN_CLASSES[int(test['pred'][i])][0]}\nT:{BIN_CLASSES[int(test['y'][i])][0]}",
                fontsize=7,
            )
    fig.suptitle(f"{name} qualitative")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_qualitative.png", dpi=160)
    plt.close(fig)

    summary = {
        "model": name,
        "device": str(DEVICE),
        "params": n_params,
        "best_epoch": int(ckpt["epoch"]),
        "epochs_ran": int(hist["epoch"].max()),
        "warmup_material": warmup_material,
        "lam": lam,
        "lr": lr,
        "batch_size": batch_size,
        "val_bin_acc": float(best["bin_acc"]),
        "val_bin_macro_f1": float(best["bin_macro_f1"]),
        "val_mat_acc": float(best["mat_acc"]),
        "test_bin_acc": float(test["bin_acc"]),
        "test_bin_macro_f1": float(test["bin_macro_f1"]),
        "test_mat_acc": float(test["mat_acc"]),
        "test_per_source_bin_acc": {k: float(v) for k, v in per.items()},
    }
    (OUT / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hierarchical", "plain", "resnet18"])
    ap.add_argument("--all", action="store_true", help="train hierarchical then plain ablation")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lam", type=float, default=0.75)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-material", type=int, default=5)
    ap.add_argument("--patience", type=int, default=10)
    args = ap.parse_args()
    models = ["hierarchical", "plain"] if args.all else [args.model]
    if models == [None]:
        ap.error("pass --model or --all")
    summaries = [train_one(m, args.epochs, args.batch_size, args.lam, args.lr, args.warmup_material, args.patience) for m in models]
    pd.DataFrame(summaries).to_csv(OUT / "ablation_comparison.csv", index=False)


if __name__ == "__main__":
    main()
