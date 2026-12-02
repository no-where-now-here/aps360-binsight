"""Paired per-sample comparison on the shared test set.

Produces per-sample predictions for the SVM (refit on train+val, same hyper-parameters as
scripts/train_baseline_svm.py) and for each CNN checkpoint, then reports:
  * accuracy / macro-F1 with 95% paired bootstrap CIs for the differences,
  * exact McNemar test on the discordant pairs (accuracy).

Runs on CPU only (keeps GPU load off the laptop).

Usage:
    python scripts/paired_compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset import BIN_CLASSES, BinSightDataset  # noqa: E402
from models import build_model  # noqa: E402
from train_baseline_svm import featurize  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

OUT = ROOT / "results" / "compare"
N_BOOT = 10000
SEED = 0
torch.set_num_threads(4)


def svm_predictions():
    df = pd.read_csv(ROOT / "data/processed/manifest.csv")
    df["abs"] = df["path"].map(lambda p: str(ROOT / "data/processed" / p))
    df["y"] = df["bin"].map(BIN_CLASSES.index)
    sets = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    X = {s: featurize(sets[s]["abs"].tolist()) for s in sets}
    X_tr = np.concatenate([X["train"], X["val"]])
    y_tr = np.concatenate([sets["train"]["y"].to_numpy(), sets["val"]["y"].to_numpy()])
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=256, random_state=42)),
        ("svm", SVC(C=1, gamma=1e-3, kernel="rbf", class_weight="balanced")),
    ])
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X["test"])
    y = sets["test"]["y"].to_numpy()
    return pred, y


def cnn_predictions(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    name = ckpt.get("name") or "hierarchical"
    cfg = ckpt.get("config") or {}
    model = build_model(name, **cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    ds = BinSightDataset(ROOT / "data/processed", "test")
    preds, ys = [], []
    with torch.no_grad():
        for x, yb, _ in DataLoader(ds, batch_size=64):
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            preds.append(logits.argmax(1).numpy())
            ys.append(yb.numpy())
    return np.concatenate(preds), np.concatenate(ys)


def paired_bootstrap(a_ok, b_ok, rng):
    n = len(a_ok)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    return (a_ok[idx].mean(1) - b_ok[idx].mean(1))


def paired_bootstrap_f1(y, pa, pb, rng):
    n = len(y)
    idx = rng.integers(0, n, size=(N_BOOT // 4, n))
    diffs = np.empty(idx.shape[0])
    for i, s in enumerate(idx):
        diffs[i] = f1_score(y[s], pa[s], average="macro") - f1_score(y[s], pb[s], average="macro")
    return diffs


def compare(name_a, pa, name_b, pb, y, rng):
    a_ok, b_ok = (pa == y).astype(float), (pb == y).astype(float)
    d_acc = a_ok.mean() - b_ok.mean()
    boot = paired_bootstrap(a_ok, b_ok, rng)
    b01 = int(((a_ok == 1) & (b_ok == 0)).sum())  # A right, B wrong
    b10 = int(((a_ok == 0) & (b_ok == 1)).sum())  # A wrong, B right
    p = binomtest(b01, b01 + b10, 0.5).pvalue if (b01 + b10) > 0 else 1.0
    f1_diffs = paired_bootstrap_f1(y, pa, pb, rng)
    f1_a = f1_score(y, pa, average="macro")
    f1_b = f1_score(y, pb, average="macro")
    return {
        "A": name_a,
        "B": name_b,
        "acc_A": float(a_ok.mean()),
        "acc_B": float(b_ok.mean()),
        "acc_diff": float(d_acc),
        "acc_diff_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "discordant_A_only": b01,
        "discordant_B_only": b10,
        "mcnemar_p": float(p),
        "f1_A": float(f1_a),
        "f1_B": float(f1_b),
        "f1_diff": float(f1_a - f1_b),
        "f1_diff_ci95": [float(np.percentile(f1_diffs, 2.5)), float(np.percentile(f1_diffs, 97.5))],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    preds = {}
    svm_pred, y = svm_predictions()
    preds["SVM"] = svm_pred
    print("SVM test acc (should be ~0.859):", float((svm_pred == y).mean()))

    cnn = {
        "ResNet18": ROOT / "results/resnet18_best.pt",
        "FirstFinal_Hier(A0)": ROOT / "results/final/hierarchical_best.pt",
        "D1_hier_v2": ROOT / "results/ablation/D1_hier_v2_best.pt",
        "D2_plain_v2": ROOT / "results/ablation/D2_plain_v2_best.pt",
    }
    for k, path in cnn.items():
        p, yy = cnn_predictions(path)
        assert np.array_equal(yy, y), "test order mismatch"
        preds[k] = p
        print(f"{k} test acc: {(p == y).mean():.4f}")

    pairs = [
        ("D1_hier_v2", "SVM"),
        ("D1_hier_v2", "ResNet18"),
        ("D1_hier_v2", "D2_plain_v2"),
        ("D1_hier_v2", "FirstFinal_Hier(A0)"),
        ("FirstFinal_Hier(A0)", "SVM"),
    ]
    results = [compare(a, preds[a], b, preds[b], y, rng) for a, b in pairs]

    per_model = {}
    for k, p in preds.items():
        per_model[k] = {
            "acc": float((p == y).mean()),
            "macro_f1": float(f1_score(y, p, average="macro")),
            "garbage_recall": float(((p == 2) & (y == 2)).sum() / max((y == 2).sum(), 1)),
            "blue_to_garbage": int(((y == 0) & (p == 2)).sum()),
        }

    out = {"n_test": int(len(y)), "n_boot": N_BOOT, "per_model": per_model, "pairs": results}
    (OUT / "paired_test.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(results).to_csv(OUT / "paired_test.csv", index=False)
    np.savez(OUT / "test_predictions.npz", y=y, **preds)

    print(json.dumps(per_model, indent=2))
    for r in results:
        print(
            f"{r['A']} - {r['B']}: acc diff {r['acc_diff']:+.3f} "
            f"95%CI [{r['acc_diff_ci95'][0]:+.3f}, {r['acc_diff_ci95'][1]:+.3f}], "
            f"discordant {r['discordant_A_only']}/{r['discordant_B_only']}, McNemar p={r['mcnemar_p']:.4f}; "
            f"F1 diff {r['f1_diff']:+.3f} 95%CI [{r['f1_diff_ci95'][0]:+.3f}, {r['f1_diff_ci95'][1]:+.3f}]"
        )


if __name__ == "__main__":
    main()
