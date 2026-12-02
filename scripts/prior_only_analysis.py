"""Prior-only (residual switched off) analysis of the hierarchical checkpoints.

For every hierarchical checkpoint, bin prediction = argmax(log prior) where prior = softmax(material) @ R.
Reports val/test accuracy and macro-F1, Garbage recall, confusion matrix, per-source accuracy, and (for the
three D1 seeds) paired tests against the SVM and against the full model. CPU only.

Usage:
    python scripts/prior_only_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dataset import BIN_CLASSES, BinSightDataset  # noqa: E402
from models import build_model  # noqa: E402
from paired_compare import compare  # noqa: E402

torch.set_num_threads(4)
ABL = ROOT / "results/ablation"
CACHE = ROOT / "results/compare/test_predictions.npz"
OUT = ROOT / "results/compare"

CKPTS = {
    "A0_hier_orig": ROOT / "results/final/hierarchical_best.pt",
    "B2_hier_noweight": ABL / "B2_hier_noweight_best.pt",
    "B1_hier_sqrt": ABL / "B1_hier_sqrt_best.pt",
    "A1_hier_sqrt_gate": ABL / "A1_hier_sqrt_gate_best.pt",
    "C1_hier_resse": ABL / "C1_hier_resse_best.pt",
    "D1_hier_v2": ABL / "D1_hier_v2_best.pt",
    "D1_hier_v2_s1": ABL / "D1_hier_v2_s1_best.pt",
    "D1_hier_v2_s2": ABL / "D1_hier_v2_s2_best.pt",
    "E1_hier_v2_nols": ABL / "E1_hier_v2_nols_best.pt",
    "E2_hier_v2_nose": ABL / "E2_hier_v2_nose_best.pt",
}


def run(model, split):
    ds = BinSightDataset(ROOT / "data/processed", split)
    full, prior, ys = [], [], []
    with torch.no_grad():
        for x, yb, _ in DataLoader(ds, batch_size=64):
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            full.append(logits.argmax(1).numpy())
            prior.append(model.last_log_prior.argmax(1).numpy())
            ys.append(yb.numpy())
    return np.concatenate(full), np.concatenate(prior), np.concatenate(ys), ds.df


def cm(y, p):
    m = np.zeros((3, 3), dtype=int)
    for t, q in zip(y, p):
        m[t, q] += 1
    return m.tolist()


def main():
    cache = dict(np.load(CACHE))
    y_cache = cache["y"]
    svm = cache["SVM"]
    rng = np.random.default_rng(0)
    res, newpreds = {}, {}
    for name, path in CKPTS.items():
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(ckpt.get("name") or "hierarchical", **(ckpt.get("config") or {}))
        model.load_state_dict(ckpt["model"])
        model.eval()
        r = {}
        for split in ("val", "test"):
            full, prior, y, df = run(model, split)
            r[split] = {
                "full_acc": float((full == y).mean()),
                "full_f1": float(f1_score(y, full, average="macro")),
                "prior_acc": float((prior == y).mean()),
                "prior_f1": float(f1_score(y, prior, average="macro")),
                "prior_garbage_recall": float(((prior == 2) & (y == 2)).sum() / max((y == 2).sum(), 1)),
                "full_garbage_recall": float(((full == 2) & (y == 2)).sum() / max((y == 2).sum(), 1)),
                "prior_confusion": cm(y, prior),
            }
            if split == "test":
                assert np.array_equal(y, y_cache)
                src = df["source"].to_numpy()
                r["test"]["prior_per_source"] = {s: float((prior[src == s] == y[src == s]).mean()) for s in np.unique(src)}
                r["test"]["full_per_source"] = {s: float((full[src == s] == y[src == s]).mean()) for s in np.unique(src)}
                newpreds[f"PRIOR_{name}"] = prior
                newpreds[f"FULL_{name}"] = full
        res[name] = r
        print(f"{name}: test full {r['test']['full_acc']:.4f}/{r['test']['full_f1']:.4f}  "
              f"prior {r['test']['prior_acc']:.4f}/{r['test']['prior_f1']:.4f} | "
              f"val full {r['val']['full_acc']:.4f}/{r['val']['full_f1']:.4f} prior {r['val']['prior_acc']:.4f}/{r['val']['prior_f1']:.4f}",
              flush=True)

    pairs = []
    for k in ("D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2"):
        pairs.append({"kind": "prior vs SVM", "run": k, **compare(f"PRIOR_{k}", newpreds[f"PRIOR_{k}"], "SVM", svm, y_cache, rng)})
        pairs.append({"kind": "prior vs full", "run": k, **compare(f"PRIOR_{k}", newpreds[f"PRIOR_{k}"], f"FULL_{k}", newpreds[f"FULL_{k}"], y_cache, rng)})
    for k in ("B1_hier_sqrt", "A1_hier_sqrt_gate", "E1_hier_v2_nols", "E2_hier_v2_nose"):
        pairs.append({"kind": "prior vs SVM", "run": k, **compare(f"PRIOR_{k}", newpreds[f"PRIOR_{k}"], "SVM", svm, y_cache, rng)})

    (OUT / "prior_only.json").write_text(json.dumps({"runs": res, "pairs": pairs}, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(OUT / "prior_only_predictions.npz", y=y_cache, **newpreds)
    for p in pairs:
        print(f"{p['kind']:14s} {p['run']:18s} acc {p['acc_A']:.4f} vs {p['acc_B']:.4f} diff {p['acc_diff']:+.3f} "
              f"CI[{p['acc_diff_ci95'][0]:+.3f},{p['acc_diff_ci95'][1]:+.3f}] p={p['mcnemar_p']:.4f} | F1 diff {p['f1_diff']:+.3f}"
              f" CI[{p['f1_diff_ci95'][0]:+.3f},{p['f1_diff_ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
