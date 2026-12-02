"""Run the key BinSight ablations one after another with low hardware load.

Light-weight safeguards (this laptop previously blue-screened with CLOCK_WATCHDOG_TIMEOUT under heavy load):
  * one run at a time, AMP, RAM-cached images, num_workers=0, optional GPU power cap
  * waits for the GPU to cool down before each run and sleeps between runs
  * resumable: a run whose summary json already exists is skipped
  * create results/ablation/STOP to make the script stop cleanly after the current run

Ablation ladder (each row changes ONE thing relative to the row above):
  A0_hier_orig       first Final run: inv weights, base aug, plain trunk, ungated residual   (results/final)
  P0_plain_orig      same trunk, no rule path                                               (results/final)
  B1_hier_sqrt       + smoothed class weights (1/sqrt n)
  A1_hier_sqrt_gate  + gated residual + L2 penalty on the residual
  C1_hier_resse      + Residual-SE backbone with avg+max pooling
  D1_hier_v2         + TrivialAugment/RandomErasing + label smoothing   (= improved primary model)
  D2_plain_v2        control: identical training recipe as D1 but WITHOUT the rule path
  B2_hier_noweight   side study: no class weights at all (otherwise as B1)

Usage:
  python scripts/run_ablation.py --power-limit 25            # run everything missing
  python scripts/run_ablation.py --only D1_hier_v2           # run a single entry
  python scripts/run_ablation.py --summarize-only            # just rebuild the table / figure
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "results" / "ablation"

V2_TRAIN = dict(weights="sqrt", aug="trivial", label_smoothing=0.05)
BACKBONE = dict(res=True, se=True, pool="avgmax")
GATE = dict(gate=True, corr_l2=0.05)

EXPERIMENTS = {
    "B1_hier_sqrt": dict(model="hierarchical", weights="sqrt"),
    "A1_hier_sqrt_gate": dict(model="hierarchical", weights="sqrt", **GATE),
    "C1_hier_resse": dict(model="hierarchical", weights="sqrt", **GATE, **BACKBONE),
    "D1_hier_v2": dict(model="hierarchical", **V2_TRAIN, **GATE, **BACKBONE),
    "D2_plain_v2": dict(model="plain", **V2_TRAIN, **BACKBONE),
    "B2_hier_noweight": dict(model="hierarchical", weights="none"),
    # gap-filling for the v2 recipe (one factor changed vs D1)
    "E1_hier_v2_nols": dict(model="hierarchical", **{**V2_TRAIN, "label_smoothing": 0.0}, **GATE, **BACKBONE),
    "E2_hier_v2_nose": dict(model="hierarchical", **V2_TRAIN, **GATE),
    # seed replicates of the two arms that the main claims rest on
    "D1_hier_v2_s1": dict(model="hierarchical", **V2_TRAIN, **GATE, **BACKBONE, seed=1),
    "D1_hier_v2_s2": dict(model="hierarchical", **V2_TRAIN, **GATE, **BACKBONE, seed=2),
    "D2_plain_v2_s1": dict(model="plain", **V2_TRAIN, **BACKBONE, seed=1),
    "D2_plain_v2_s2": dict(model="plain", **V2_TRAIN, **BACKBONE, seed=2),
}

# Rows shown in the table (existing results from the first run + SVM / ResNet baselines live elsewhere).
TABLE_ORDER = [
    ("P0_plain_orig", "Plain CNN (inv w, base aug)", ROOT / "results/final/plain_summary.json"),
    ("A0_hier_orig", "Hierarchical (inv w, base aug) [first Final run]", ROOT / "results/final/hierarchical_summary.json"),
    ("B2_hier_noweight", "  + no class weights (side study)", OUT_DIR / "B2_hier_noweight_summary.json"),
    ("B1_hier_sqrt", "  + smoothed weights 1/sqrt(n)", OUT_DIR / "B1_hier_sqrt_summary.json"),
    ("A1_hier_sqrt_gate", "  + gated residual + L2", OUT_DIR / "A1_hier_sqrt_gate_summary.json"),
    ("C1_hier_resse", "  + Residual-SE + avg/max pool", OUT_DIR / "C1_hier_resse_summary.json"),
    ("D1_hier_v2", "  + TrivialAugment + label smoothing (v2)", OUT_DIR / "D1_hier_v2_summary.json"),
    ("D2_plain_v2", "Plain CNN, same v2 recipe (control)", OUT_DIR / "D2_plain_v2_summary.json"),
    ("E1_hier_v2_nols", "  D1 without label smoothing", OUT_DIR / "E1_hier_v2_nols_summary.json"),
    ("E2_hier_v2_nose", "  D1 without Residual-SE / avg+max pool", OUT_DIR / "E2_hier_v2_nose_summary.json"),
    ("D1_hier_v2_s1", "  D1 seed 1", OUT_DIR / "D1_hier_v2_s1_summary.json"),
    ("D1_hier_v2_s2", "  D1 seed 2", OUT_DIR / "D1_hier_v2_s2_summary.json"),
    ("D2_plain_v2_s1", "Plain CNN, v2 recipe, seed 1", OUT_DIR / "D2_plain_v2_s1_summary.json"),
    ("D2_plain_v2_s2", "Plain CNN, v2 recipe, seed 2", OUT_DIR / "D2_plain_v2_s2_summary.json"),
]


def gpu_temp():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        return int(r.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return -1


def wait_cool(max_temp=75, resume_temp=65, poll=15):
    t = gpu_temp()
    if t > max_temp:
        print(f"[cooldown] GPU at {t}C > {max_temp}C, waiting until <= {resume_temp}C ...", flush=True)
        while t > resume_temp:
            time.sleep(poll)
            t = gpu_temp()
        print(f"[cooldown] GPU now {t}C, continuing", flush=True)


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{nd}f}"


def summarize():
    rows = []
    for key, label, path in TABLE_ORDER:
        if not path.exists():
            continue
        s = json.loads(path.read_text(encoding="utf-8"))
        src = s.get("test_per_source_bin_acc", {})
        rows.append({
            "id": key, "setting": label, "params": s["params"], "best_epoch": s["best_epoch"],
            "test_bin_acc": s["test_bin_acc"], "test_bin_macro_f1": s["test_bin_macro_f1"],
            "test_mat_acc": s["test_mat_acc"],
            "prior_only_acc": s.get("test_prior_only_bin_acc"),
            "prior_only_f1": s.get("test_prior_only_bin_macro_f1"),
            "acc_taco": src.get("taco"), "acc_trashnet": src.get("trashnet"), "acc_kaggle": src.get("kaggle"),
        })
    if not rows:
        print("no results yet")
        return
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "ablation_table.csv", index=False)

    lines = ["| ID | Setting | Params | Bin acc | Macro-F1 | Mat acc | Prior-only acc | Prior-only F1 | TACO | TrashNet | Kaggle |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['setting'].strip()} | {r['params']/1e6:.2f}M | {fmt(r['test_bin_acc'])} | "
            f"{fmt(r['test_bin_macro_f1'])} | {fmt(r['test_mat_acc'])} | {fmt(r['prior_only_acc'])} | "
            f"{fmt(r['prior_only_f1'])} | {fmt(r['acc_taco'])} | {fmt(r['acc_trashnet'])} | {fmt(r['acc_kaggle'])} |"
        )
    # reference baselines
    refs = []
    for name, p in (("HOG+HSV+SVM", ROOT / "results/svm_summary.json"), ("ResNet-18 (pretrained)", ROOT / "results/resnet18_summary.json")):
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            src = s.get("test_per_source_bin_acc", {})
            refs.append(f"| ref | {name} | - | {fmt(s['test_bin_acc'])} | {fmt(s['test_bin_macro_f1'])} | "
                        f"{fmt(s.get('test_mat_acc'))} | - | - | {fmt(src.get('taco'))} | {fmt(src.get('trashnet'))} | {fmt(src.get('kaggle'))} |")
    (OUT_DIR / "ablation_table.md").write_text("\n".join(lines + refs) + "\n", encoding="utf-8")
    print("\n".join(lines + refs))

    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["test_bin_acc"], width=0.4, label="bin acc")
    ax.bar([i + 0.2 for i in x], df["test_bin_macro_f1"], width=0.4, label="macro-F1")
    for ref_name, p, ls in (("SVM", ROOT / "results/svm_summary.json", "--"), ("ResNet-18", ROOT / "results/resnet18_summary.json", ":")):
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8"))["test_bin_acc"]
            ax.axhline(v, color="gray", linestyle=ls, linewidth=1)
            ax.text(len(df) - 0.5, v + 0.005, f"{ref_name} acc {v:.3f}", ha="right", fontsize=7, color="gray")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["id"], rotation=30, ha="right", fontsize=7)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("BinSight ablation ladder (test split)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_bar.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="run only these experiment ids")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--power-limit", type=int, default=0, help="GPU watt cap via nvidia-smi (0 = skip)")
    ap.add_argument("--cooldown", type=int, default=45, help="seconds to sleep between runs")
    ap.add_argument("--max-temp", type=int, default=75)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize()
        return

    import train_final  # noqa: E402  (imports torch)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_final.set_gpu_power_limit(args.power_limit)
    todo = args.only or list(EXPERIMENTS)
    for tag in todo:
        if (OUT_DIR / "STOP").exists():
            print("[stop] STOP file found, exiting", flush=True)
            break
        if (OUT_DIR / f"{tag}_summary.json").exists():
            print(f"[skip] {tag} already done", flush=True)
            continue
        wait_cool(max_temp=args.max_temp)
        cfg = {**EXPERIMENTS[tag], "tag": tag, "epochs": args.epochs, "out_dir": "results/ablation"}
        t0 = time.time()
        train_final.train_one(cfg)
        print(f"[done] {tag} in {(time.time() - t0) / 60:.1f} min", flush=True)
        summarize()
        time.sleep(args.cooldown)
    summarize()


if __name__ == "__main__":
    main()
