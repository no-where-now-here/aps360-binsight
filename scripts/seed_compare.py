"""Multi-seed + gap-filling comparison for the v2 recipe.

Reuses the SVM / ResNet / first-Final predictions cached by scripts/paired_compare.py
(results/compare/test_predictions.npz) so the SVM is not refit. Adds the CNN checkpoints
produced by the seed and gap-filling runs, then reports:
  * mean +- sd of test bin accuracy and macro-F1 across seeds for each arm,
  * per-seed paired differences (D1 - SVM, D1 - D2, E1 - D1, E2 - D1) with McNemar p.

Usage (after scripts/run_ablation.py has finished):
    python scripts/seed_compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from paired_compare import cnn_predictions, compare  # noqa: E402

CACHE = ROOT / "results/compare/test_predictions.npz"
OUT = ROOT / "results/compare"
ABL = ROOT / "results/ablation"
SEED = 0


def main():
    cache = dict(np.load(CACHE))
    y = cache.pop("y")
    preds = dict(cache)

    runs = {
        "D1_hier_v2": ABL / "D1_hier_v2_best.pt",
        "D1_hier_v2_s1": ABL / "D1_hier_v2_s1_best.pt",
        "D1_hier_v2_s2": ABL / "D1_hier_v2_s2_best.pt",
        "D2_plain_v2": ABL / "D2_plain_v2_best.pt",
        "D2_plain_v2_s1": ABL / "D2_plain_v2_s1_best.pt",
        "D2_plain_v2_s2": ABL / "D2_plain_v2_s2_best.pt",
        "E1_hier_v2_nols": ABL / "E1_hier_v2_nols_best.pt",
        "E2_hier_v2_nose": ABL / "E2_hier_v2_nose_best.pt",
    }
    for k, path in runs.items():
        if k in preds:
            continue
        if not path.exists():
            print(f"[missing] {k}")
            continue
        p, yy = cnn_predictions(path)
        assert np.array_equal(yy, y)
        preds[k] = p
        print(f"{k}: acc {(p == y).mean():.4f}, F1 {f1_score(y, p, average='macro'):.4f}")
    np.savez(CACHE, y=y, **preds)

    rng = np.random.default_rng(SEED)

    def stats(keys):
        ks = [k for k in keys if k in preds]
        acc = [float((preds[k] == y).mean()) for k in ks]
        f1 = [float(f1_score(y, preds[k], average="macro")) for k in ks]
        return {
            "runs": ks,
            "acc": acc, "acc_mean": float(np.mean(acc)), "acc_sd": float(np.std(acc, ddof=1)) if len(acc) > 1 else None,
            "f1": f1, "f1_mean": float(np.mean(f1)), "f1_sd": float(np.std(f1, ddof=1)) if len(f1) > 1 else None,
        }

    arms = {
        "D1 (v2 hierarchical)": stats(["D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2"]),
        "D2 (v2 plain control)": stats(["D2_plain_v2", "D2_plain_v2_s1", "D2_plain_v2_s2"]),
        "E1 (D1 without label smoothing)": stats(["E1_hier_v2_nols"]),
        "E2 (D1 without Residual-SE / avg+max)": stats(["E2_hier_v2_nose"]),
        "SVM (deterministic)": stats(["SVM"]),
        "ResNet-18 (single seed)": stats(["ResNet18"]),
    }

    # per-seed pairs: same seed index on both sides of the comparison
    seed_pairs = []
    for suffix, d1, d2 in (("seed0", "D1_hier_v2", "D2_plain_v2"),
                            ("seed1", "D1_hier_v2_s1", "D2_plain_v2_s1"),
                            ("seed2", "D1_hier_v2_s2", "D2_plain_v2_s2")):
        if d1 in preds and d2 in preds:
            seed_pairs.append({"seed": suffix, **compare(d1, preds[d1], d2, preds[d2], y, rng)})
    d1_vs_svm = [{"seed": k, **compare(k, preds[k], "SVM", preds["SVM"], y, rng)}
                 for k in ["D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2"] if k in preds]
    ablate = [
        compare("D1_hier_v2", preds["D1_hier_v2"], "E1_hier_v2_nols", preds["E1_hier_v2_nols"], y, rng)
        if "E1_hier_v2_nols" in preds else None,
        compare("D1_hier_v2", preds["D1_hier_v2"], "E2_hier_v2_nose", preds["E2_hier_v2_nose"], y, rng)
        if "E2_hier_v2_nose" in preds else None,
    ]
    ablate = [a for a in ablate if a]

    out = {"n_test": int(len(y)), "arms": arms, "d1_minus_d2_per_seed": seed_pairs,
           "d1_minus_svm_per_seed": d1_vs_svm, "gap_fill_vs_d1": ablate}
    (OUT / "seed_compare.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n== arms (mean +- sd over seeds) ==")
    for name, s in arms.items():
        if not s["runs"]:
            continue
        sd_a = f"{s['acc_sd']:.4f}" if s["acc_sd"] is not None else "-"
        sd_f = f"{s['f1_sd']:.4f}" if s["f1_sd"] is not None else "-"
        print(f"{name}: n={len(s['runs'])}  acc {s['acc_mean']:.4f} +- {sd_a}   F1 {s['f1_mean']:.4f} +- {sd_f}   {s['runs']}")
    print("\n== D1 - D2 per seed ==")
    for r in seed_pairs:
        print(f"{r['seed']}: acc {r['acc_diff']:+.3f} CI[{r['acc_diff_ci95'][0]:+.3f},{r['acc_diff_ci95'][1]:+.3f}] "
              f"p={r['mcnemar_p']:.4f}  F1 {r['f1_diff']:+.3f}")
    print("\n== D1 - SVM per seed ==")
    for r in d1_vs_svm:
        print(f"{r['seed']}: acc {r['acc_diff']:+.3f} CI[{r['acc_diff_ci95'][0]:+.3f},{r['acc_diff_ci95'][1]:+.3f}] "
              f"p={r['mcnemar_p']:.4f}  F1 {r['f1_diff']:+.3f}")
    print("\n== gap-fill vs D1 ==")
    for r in ablate:
        print(f"{r['A']} - {r['B']}: acc {r['acc_diff']:+.3f} CI[{r['acc_diff_ci95'][0]:+.3f},{r['acc_diff_ci95'][1]:+.3f}] "
              f"p={r['mcnemar_p']:.4f}  F1 {r['f1_diff']:+.3f}")


if __name__ == "__main__":
    main()
