"""Final-stage training: hierarchical / plain ablation / optional resnet18.

Runs on any CUDA GPU (local RTX 5050 or Colab T4), with low-load settings:
  - images cached in RAM (no repeated disk reads / JPEG decoding)
  - num_workers=0 (no extra CPU worker processes)
  - mixed precision (AMP) to cut GPU power and compute
  - optional GPU power cap via nvidia-smi (--power-limit, needs admin on Windows)

Improvement / ablation switches (all default to the first Final run's behaviour):
  --weights {none,inv,sqrt,cb}   class weights for the loss          (default inv)
  --label-smoothing 0.05         label smoothing in both CE terms
  --aug {base,trivial}           TrivialAugment + RandomErasing
  --res --se --pool avgmax       Residual / SE / avg+max pooling backbone
  --gate --corr-l2 0.05          gated residual correction + L2 penalty on it

Examples:
  python scripts/train_final.py --all --epochs 40
  python scripts/train_final.py --model hierarchical --tag hier_v2 --weights sqrt --gate --corr-l2 0.05 \
         --res --se --pool avgmax --aug trivial --label-smoothing 0.05 --out-dir results/ablation
  python scripts/train_final.py --model hierarchical --epochs 2 --smoke
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import BIN_CLASSES, BinSightDataset  # noqa: E402
from models import build_model, count_parameters  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_CFG = dict(
    model="hierarchical", tag=None, epochs=40, batch_size=64, lam=0.75, lr=1e-3,
    warmup_material=5, patience=10, weights="inv", label_smoothing=0.0, aug="base",
    res=False, se=False, pool="avg", gate=False, corr_l2=0.0,
    amp=True, out_dir="results/final", smoke=False, seed=0,
)


def set_gpu_power_limit(watts: int):
    """Try to cap GPU board power with nvidia-smi. Silently skipped if not permitted."""
    if DEVICE.type != "cuda" or watts <= 0:
        return
    try:
        r = subprocess.run(["nvidia-smi", "-pl", str(watts)], capture_output=True, text=True, timeout=20)
        msg = (r.stdout + r.stderr).strip().splitlines()
        print(f"[power] nvidia-smi -pl {watts}: {msg[-1] if msg else 'no output'}")
    except Exception as e:  # noqa: BLE001
        print(f"[power] could not set power limit ({e}); continuing")


def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def macro_f1(pred, y):
    f1s = []
    for c in range(len(BIN_CLASSES)):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1s.append(2 * p * r / (p + r + 1e-8))
    return float(np.mean(f1s))


def amp_ctx(cfg):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cfg["amp"] and DEVICE.type == "cuda")


@torch.no_grad()
def evaluate(model, loader, ce_bin, ce_mat, lam, cfg):
    model.eval()
    tot_loss = tot_bin = tot_mat = n = 0
    preds, prior_preds, ys = [], [], []
    for x, yb, ym in loader:
        x, yb, ym = x.to(DEVICE), yb.to(DEVICE), ym.to(DEVICE)
        with amp_ctx(cfg):
            pb, pm = model(x)
        pb, pm = pb.float(), pm.float()
        loss = ce_bin(pb, yb) + lam * ce_mat(pm, ym)
        bs = x.size(0)
        tot_loss += loss.item() * bs
        tot_bin += accuracy(pb, yb) * bs
        tot_mat += accuracy(pm, ym) * bs
        n += bs
        preds.append(pb.argmax(1).cpu())
        lp = getattr(model, "last_log_prior", None)
        if lp is not None:
            prior_preds.append(lp.argmax(1).cpu())
        ys.append(yb.cpu())
    pred = torch.cat(preds).numpy()
    y = torch.cat(ys).numpy()
    out = {
        "loss": tot_loss / max(n, 1),
        "bin_acc": tot_bin / max(n, 1),
        "mat_acc": tot_mat / max(n, 1),
        "bin_macro_f1": macro_f1(pred, y),
        "pred": pred,
        "y": y,
    }
    if prior_preds:  # hierarchical only: accuracy of the pure material->rule prior (residual switched off)
        pp = torch.cat(prior_preds).numpy()
        out["prior_bin_acc"] = float((pp == y).mean())
        out["prior_bin_macro_f1"] = macro_f1(pp, y)
        out["prior_pred"] = pp
    return out


def model_kwargs(cfg):
    if cfg["model"] == "resnet18":
        return {}
    kw = dict(res=cfg["res"], se=cfg["se"], pool=cfg["pool"])
    if cfg["model"].startswith("hier"):
        kw["gate"] = cfg["gate"]
    return kw


def set_seed(seed: int):
    """Seed torch and numpy (data order, augmentation, init). Runs before v2 were effectively unseeded."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_one(cfg):
    cfg = {**DEFAULT_CFG, **cfg}
    set_seed(cfg["seed"])
    name = cfg["model"]
    tag = cfg["tag"] or name
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    smoke = cfg["smoke"]

    train_ds = BinSightDataset(ROOT / "data/processed", "train", cache=True, aug=cfg["aug"])
    val_ds = BinSightDataset(ROOT / "data/processed", "val", cache=True)
    test_ds = BinSightDataset(ROOT / "data/processed", "test", cache=True)
    base_train = train_ds
    if smoke:  # tiny subset: only checks that the GPU pipeline runs end-to-end
        train_ds = Subset(train_ds, range(min(256, len(train_ds))))
        val_ds = Subset(val_ds, range(min(128, len(val_ds))))
        test_ds = Subset(test_ds, range(min(128, len(test_ds))))

    # num_workers=0: everything stays in the main process -> lowest CPU spikes.
    bs = cfg["batch_size"]
    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=0)

    mkw = model_kwargs(cfg)
    model = build_model(name, **mkw).to(DEVICE)
    n_params = count_parameters(model)
    print(f"[{tag}] device={DEVICE} amp={cfg['amp']} params={n_params:,} cfg={ {k: v for k, v in cfg.items() if k not in ('out_dir',)} }", flush=True)

    ls = cfg["label_smoothing"]
    ce_bin = nn.CrossEntropyLoss(weight=base_train.class_weights("bin", cfg["weights"]).to(DEVICE), label_smoothing=ls)
    ce_mat = nn.CrossEntropyLoss(weight=base_train.class_weights("material", cfg["weights"]).to(DEVICE), label_smoothing=ls)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and DEVICE.type == "cuda")

    history = []
    best = {"bin_macro_f1": -1.0}
    best_path = out / f"{tag}_best.pt"
    bad_epochs = 0
    lam = cfg["lam"]

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        # Warm up material head first: emphasize material loss early so the rule prior has a signal.
        cur_lam = 1.5 if epoch <= cfg["warmup_material"] else lam
        run_loss = run_bin = run_mat = run_n = 0
        for x, yb, ym in tqdm(train_loader, desc=f"{tag} ep{epoch}", leave=False):
            x, yb, ym = x.to(DEVICE, non_blocking=True), yb.to(DEVICE), ym.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with amp_ctx(cfg):
                pb, pm = model(x)
            pb, pm = pb.float(), pm.float()
            loss = ce_bin(pb, yb) + cur_lam * ce_mat(pm, ym)
            if cfg["corr_l2"] > 0 and hasattr(model, "aux_loss"):
                loss = loss + cfg["corr_l2"] * model.aux_loss().to(loss.device)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            b = x.size(0)
            run_loss += loss.item() * b
            run_bin += accuracy(pb.detach(), yb) * b
            run_mat += accuracy(pm.detach(), ym) * b
            run_n += b
        sched.step()
        val = evaluate(model, val_loader, ce_bin, ce_mat, lam, cfg)
        row = {
            "epoch": epoch, "lam": cur_lam,
            "train_loss": run_loss / run_n, "train_bin_acc": run_bin / run_n, "train_mat_acc": run_mat / run_n,
            "val_loss": val["loss"], "val_bin_acc": val["bin_acc"], "val_mat_acc": val["mat_acc"],
            "val_bin_macro_f1": val["bin_macro_f1"],
            "val_prior_bin_acc": val.get("prior_bin_acc", float("nan")),
        }
        history.append(row)
        print(
            f"[{tag}] ep{epoch:02d} train_bin={row['train_bin_acc']:.3f} train_mat={row['train_mat_acc']:.3f} "
            f"val_bin={row['val_bin_acc']:.3f} val_mat={row['val_mat_acc']:.3f} f1={row['val_bin_macro_f1']:.3f}",
            flush=True,
        )
        if val["bin_macro_f1"] > best["bin_macro_f1"]:
            best = {**val, "epoch": epoch}
            if not smoke:
                torch.save({"model": model.state_dict(), "epoch": epoch, "name": name, "config": mkw}, best_path)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"[{tag}] early stop at epoch {epoch}")
                break

    if smoke:
        print(f"[{tag}] SMOKE TEST OK on {DEVICE}")
        return {}

    ckpt = torch.load(best_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, test_loader, ce_bin, ce_mat, lam, cfg)
    manifest = pd.read_csv(ROOT / "data/processed/manifest.csv")
    tm = manifest[manifest["split"] == "test"].reset_index(drop=True)
    tm["pred"] = test["pred"]
    tm["y"] = test["y"]
    per = tm.assign(ok=lambda d: d.pred == d.y).groupby("source").ok.mean().to_dict()
    per_prior = {}
    if "prior_pred" in test:
        tm["pp"] = test["prior_pred"]
        per_prior = tm.assign(ok=lambda d: d.pp == d.y).groupby("source").ok.mean().to_dict()
    cm = pd.crosstab(pd.Series(test["y"], name="true"), pd.Series(test["pred"], name="pred")).reindex(
        index=range(3), columns=range(3), fill_value=0
    )

    hist = pd.DataFrame(history)
    hist.to_csv(out / f"{tag}_history.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(hist["epoch"], hist["train_loss"], label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], label="val")
    ax[0].set_title(f"{tag} loss")
    ax[0].legend()
    ax[1].plot(hist["epoch"], hist["train_bin_acc"], label="train bin")
    ax[1].plot(hist["epoch"], hist["val_bin_acc"], label="val bin")
    ax[1].plot(hist["epoch"], hist["val_mat_acc"], label="val mat")
    ax[1].set_title(f"{tag} accuracy")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    cidx = np.where(test["pred"] == test["y"])[0][:8]
    widx = np.where(test["pred"] != test["y"])[0][:8]
    for row_i, idxs in ((0, cidx), (1, widx)):
        for j, i in enumerate(idxs):
            axes[row_i, j].imshow(plt.imread(ROOT / "data/processed" / tm.at[int(i), "path"]))
            axes[row_i, j].axis("off")
            axes[row_i, j].set_title(
                f"P:{BIN_CLASSES[int(test['pred'][i])][0]}\nT:{BIN_CLASSES[int(test['y'][i])][0]}", fontsize=7
            )
    for ax_ in axes.ravel():
        ax_.axis("off")
    fig.suptitle(f"{tag} qualitative")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_qualitative.png", dpi=160)
    plt.close(fig)

    summary = {
        "tag": tag, "model": name, "device": str(DEVICE), "params": n_params,
        "best_epoch": int(ckpt["epoch"]), "epochs_ran": int(hist["epoch"].max()),
        "config": {k: v for k, v in cfg.items() if k not in ("out_dir", "smoke")},
        "val_bin_acc": float(best["bin_acc"]),
        "val_bin_macro_f1": float(best["bin_macro_f1"]),
        "val_mat_acc": float(best["mat_acc"]),
        "test_bin_acc": float(test["bin_acc"]),
        "test_bin_macro_f1": float(test["bin_macro_f1"]),
        "test_mat_acc": float(test["mat_acc"]),
        "test_prior_only_bin_acc": test.get("prior_bin_acc"),
        "test_prior_only_bin_macro_f1": test.get("prior_bin_macro_f1"),
        "test_per_source_bin_acc": {k: float(v) for k, v in per.items()},
        "test_prior_only_per_source_bin_acc": {k: float(v) for k, v in per_prior.items()},
        "test_confusion_matrix_rows_true_cols_pred": cm.values.tolist(),
    }
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hierarchical", "plain", "resnet18"])
    ap.add_argument("--all", action="store_true", help="train hierarchical then plain ablation")
    ap.add_argument("--tag", default=None, help="run name used for output file names")
    ap.add_argument("--out-dir", default=DEFAULT_CFG["out_dir"])
    ap.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULT_CFG["batch_size"])
    ap.add_argument("--lam", type=float, default=DEFAULT_CFG["lam"])
    ap.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"])
    ap.add_argument("--warmup-material", type=int, default=DEFAULT_CFG["warmup_material"])
    ap.add_argument("--patience", type=int, default=DEFAULT_CFG["patience"])
    ap.add_argument("--weights", choices=["none", "inv", "sqrt", "cb"], default=DEFAULT_CFG["weights"])
    ap.add_argument("--label-smoothing", type=float, default=DEFAULT_CFG["label_smoothing"])
    ap.add_argument("--aug", choices=["base", "trivial"], default=DEFAULT_CFG["aug"])
    ap.add_argument("--res", action="store_true", help="residual shortcuts in each block")
    ap.add_argument("--se", action="store_true", help="Squeeze-and-Excitation in each block")
    ap.add_argument("--pool", choices=["avg", "avgmax"], default=DEFAULT_CFG["pool"])
    ap.add_argument("--gate", action="store_true", help="gated residual correction (hierarchical only)")
    ap.add_argument("--corr-l2", type=float, default=DEFAULT_CFG["corr_l2"])
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--seed", type=int, default=DEFAULT_CFG["seed"])
    ap.add_argument("--power-limit", type=int, default=0, help="cap GPU watts via nvidia-smi (0 = skip)")
    ap.add_argument("--smoke", action="store_true", help="tiny subset run to test the GPU pipeline")
    args = ap.parse_args()

    models = ["hierarchical", "plain"] if args.all else [args.model]
    if models == [None]:
        ap.error("pass --model or --all")

    set_gpu_power_limit(args.power_limit)
    base = dict(
        epochs=args.epochs, batch_size=args.batch_size, lam=args.lam, lr=args.lr,
        warmup_material=args.warmup_material, patience=args.patience, weights=args.weights,
        label_smoothing=args.label_smoothing, aug=args.aug, res=args.res, se=args.se, pool=args.pool,
        gate=args.gate, corr_l2=args.corr_l2, amp=not args.no_amp, out_dir=args.out_dir, smoke=args.smoke,
        seed=args.seed,
    )
    summaries = [train_one({**base, "model": m, "tag": args.tag if len(models) == 1 else None}) for m in models]
    if not args.smoke and args.all:
        out = ROOT / args.out_dir
        pd.DataFrame(summaries).drop(columns=["config", "test_per_source_bin_acc",
                                              "test_prior_only_per_source_bin_acc",
                                              "test_confusion_matrix_rows_true_cols_pred"]).to_csv(
            out / "ablation_comparison.csv", index=False)


if __name__ == "__main__":
    main()
