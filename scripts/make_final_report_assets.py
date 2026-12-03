"""Build every figure / table used by 03_final_report/final.tex.

Outputs (03_final_report/figures, 03_final_report/tables):
  fig1_overview.png     architecture diagram + three REAL test photos with the model's outputs
  fig_qualitative.png   random correct / random wrong test predictions (seed 0, no cherry-picking)
  fig_data.png          one random training example per material (seed 0)
  tab_results.tex       ablation ladder next to SVM / ResNet-18 (mean +- sd over 3 seeds for the final recipe)
  tab_data.tex          split / source statistics

The checkpoint used for the figures is the final-recipe seed with the best VALIDATION macro-F1.
CPU only.

    python scripts/make_final_report_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import BIN_CLASSES, MATERIAL_CLASSES, BinSightDataset  # noqa: E402
from models import build_model  # noqa: E402

OUT = ROOT / "03_final_report"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
ABL = ROOT / "results/ablation"
BIN_NAMES = ["Blue", "Green", "Garbage"]
BIN_COL = {"Blue": "#3b6fd4", "Green": "#3aa655", "Garbage": "#6b6b6b"}
torch.set_num_threads(4)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ pick final checkpoint by VALIDATION F1
SEEDS = {"D1_hier_v2": 0, "D1_hier_v2_s1": 1, "D1_hier_v2_s2": 2}
val_f1 = {k: load_json(ABL / f"{k}_summary.json")["val_bin_macro_f1"] for k in SEEDS}
BEST = max(val_f1, key=val_f1.get)
print("validation macro-F1 per seed:", {k: round(v, 4) for k, v in val_f1.items()}, "-> figures use", BEST)

ckpt = torch.load(ABL / f"{BEST}_best.pt", map_location="cpu", weights_only=True)
model = build_model(ckpt["name"], **ckpt["config"])
model.load_state_dict(ckpt["model"])
model.eval()

manifest = pd.read_csv(ROOT / "data/processed/manifest.csv")
test_df = manifest[manifest.split == "test"].reset_index(drop=True)
ds = BinSightDataset(ROOT / "data/processed", "test")
assert len(ds) == len(test_df)

bin_p, mat_p, ys, ymat = [], [], [], []
with torch.no_grad():
    for x, yb, ym in DataLoader(ds, batch_size=64):
        lb, lm = model(x)
        bin_p.append(torch.softmax(lb, 1).numpy())
        mat_p.append(torch.softmax(lm, 1).numpy())
        ys.append(yb.numpy())
        ymat.append(ym.numpy())
bin_p, mat_p, y, ymat = map(np.concatenate, (bin_p, mat_p, ys, ymat))
pred = bin_p.argmax(1)
print("test acc of figure checkpoint:", float((pred == y).mean()))


def img_of(i, df=test_df):
    return Image.open(ROOT / "data/processed" / df.at[i, "path"]).convert("RGB")


# ------------------------------------------------------------------ Figure 1
def box(ax, x, y, w, h, text, fc, fs=6.2, ec="#333333", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#222222",
                                 connectionstyle=f"arc3,rad={rad}"))


rng = np.random.default_rng(0)
ex_idx = {}
for c in range(3):
    ok = np.where((y == c) & (pred == c))[0]
    ex_idx[c] = int(rng.choice(ok))

fig = plt.figure(figsize=(5.8, 3.0), dpi=230)
ax = fig.add_axes([0, 0.39, 1, 0.61])
ax.set_xlim(0, 100)
ax.set_ylim(0, 30)
ax.axis("off")
box(ax, 0.8, 11.0, 9.5, 7, "RGB photo\n224$\\times$224", "#e8f0fe")
box(ax, 15, 7.0, 21, 15, "From-scratch CNN\n4 stages: Conv-BN-ReLU$\\times$2\n+ residual 1$\\times$1 + SE\n+ MaxPool\navg$\\,\\|\\,$max pooling (512-d)", "#fff4d6", fs=5.6)
box(ax, 43, 21, 17, 7, "Material head\n7-way softmax $p_m$", "#e6f4ea", fs=5.8)
box(ax, 66, 21, 19, 7, "Rule matrix $R$ (7$\\times$3)\nlearnable, Toronto init", "#fde7d6", fs=5.6)
box(ax, 43, 1.5, 17, 7, "Gated correction\n$g(h)\\cdot c(h)$", "#f3e8fd", fs=5.8)
box(ax, 66, 7.5, 19, 7, "$\\log(p_m R)\\;+\\;g(h)\\,c(h)$", "#ececec", fs=5.8)
box(ax, 89, 7.5, 10, 7, "Bin:\nBlue/Green/\nGarbage", "#d6e4ff", fs=5.2, bold=True)
arrow(ax, (11.2, 14.5), (14.6, 14.5))
arrow(ax, (36.3, 19), (42.6, 24.5), rad=-0.1)
arrow(ax, (36.3, 10), (42.6, 5), rad=0.1)
arrow(ax, (60.5, 24.5), (65.6, 24.5))
arrow(ax, (75.5, 20.7), (75.5, 15.2))
arrow(ax, (60.5, 5), (69, 7.0), rad=-0.1)
arrow(ax, (85.6, 11), (88.6, 11))
ax.text(76.5, 17.8, "prior $p_mR$", fontsize=5.3, color="#a04000", ha="left", va="center")
ax.text(37, 13.5, "shared features $h$", fontsize=5.0, color="#555555", style="italic", ha="left")
ax.text(1, 0.2, "Material head is supervised too (multi-task loss $\\mathrm{CE}_{bin}+\\lambda\\,\\mathrm{CE}_{mat}$).",
        fontsize=5.3, color="#555555")

# three real photos with the model's output
for k, c in enumerate(range(3)):
    i = ex_idx[c]
    left = 0.015 + k * 0.33
    axi = fig.add_axes([left, 0.03, 0.115, 0.31])
    axi.imshow(img_of(i))
    axi.axis("off")
    axt = fig.add_axes([left + 0.12, 0.03, 0.2, 0.31])
    axt.axis("off")
    m = int(mat_p[i].argmax())
    srcname = test_df.at[i, "source"]
    axt.text(0, 0.98, f"real test photo ({srcname})", fontsize=5.4, color="#555555", va="top")
    axt.text(0, 0.80, f"true: {BIN_NAMES[y[i]]} / {test_df.at[i, 'material']}", fontsize=6, va="top")
    axt.text(0, 0.62, f"material: {MATERIAL_CLASSES[m]} ({mat_p[i, m]:.2f})", fontsize=6, va="top")
    for j in range(3):
        yy = 0.40 - j * 0.14
        axt.add_patch(plt.Rectangle((0.0, yy - 0.05), 0.85 * bin_p[i, j], 0.09, color=BIN_COL[BIN_NAMES[j]]))
        axt.text(0.88 * max(bin_p[i, j], 0.0) + 0.02, yy - 0.005, f"{BIN_NAMES[j]} {bin_p[i, j]:.2f}", fontsize=5.4, va="center")
    axt.set_xlim(0, 1.45)
    axt.set_ylim(0, 1)
fig.savefig(FIG / "fig1_overview.png", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("figure 1 examples (test indices):", ex_idx)

# ------------------------------------------------------------------ qualitative: random correct / wrong
rng = np.random.default_rng(0)
correct = rng.choice(np.where(pred == y)[0], 6, replace=False)
wrong = rng.choice(np.where(pred != y)[0], 6, replace=False)
fig, axes = plt.subplots(2, 6, figsize=(5.8, 2.3), dpi=230)
for r, idxs in enumerate((correct, wrong)):
    for j, i in enumerate(idxs):
        a = axes[r, j]
        a.imshow(img_of(int(i)))
        a.axis("off")
        m = int(mat_p[i].argmax())
        a.set_title(f"T:{BIN_NAMES[y[i]]}  P:{BIN_NAMES[pred[i]]} ({bin_p[i, pred[i]]:.2f})\n"
                    f"mat: {MATERIAL_CLASSES[m]} (true {test_df.at[int(i), 'material']})",
                    fontsize=4.9, color="#0a7a2f" if r == 0 else "#b3261e", linespacing=1.2)
fig.text(0.003, 0.74, "random correct", rotation=90, fontsize=6, va="center")
fig.text(0.003, 0.28, "random wrong", rotation=90, fontsize=6, va="center")
fig.tight_layout(rect=(0.012, 0, 1, 1), h_pad=0.6, w_pad=0.3)
fig.savefig(FIG / "fig_qualitative.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
chosen = {"correct": [int(i) for i in correct], "wrong": [int(i) for i in wrong]}
(FIG / "qualitative_indices.json").write_text(json.dumps(chosen), encoding="utf-8")

# error structure of the figure checkpoint
errs = pd.DataFrame({"y": y, "p": pred, "src": test_df["source"], "mat": test_df["material"]})
err_stats = {
    "n_errors": int((pred != y).sum()),
    "blue_to_garbage": int(((y == 0) & (pred == 2)).sum()),
    "garbage_to_blue": int(((y == 2) & (pred == 0)).sum()),
    "garbage_recall": float(((y == 2) & (pred == 2)).sum() / (y == 2).sum()),
    "garbage_by_material_recall": {m: float(((errs.mat == m) & (errs.y == 2) & (errs.p == 2)).sum() / max(((errs.mat == m) & (errs.y == 2)).sum(), 1)) for m in ("other", "plastic", "glass")},
    "garbage_by_material_n": {m: int(((errs.mat == m) & (errs.y == 2)).sum()) for m in ("other", "plastic", "glass")},
    "green_tissue_like_paper_green": int(((errs.mat == "paper") & (errs.y == 1)).sum()),
}
(FIG / "error_stats.json").write_text(json.dumps(err_stats, indent=2), encoding="utf-8")
print("error stats:", err_stats)

# ------------------------------------------------------------------ data examples: 1 random train image per material
train_df = manifest[manifest.split == "train"].reset_index(drop=True)
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 7, figsize=(5.8, 1.05), dpi=230)
for a, mat in zip(axes, MATERIAL_CLASSES):
    sub = train_df[train_df.material == mat]
    i = int(rng.choice(sub.index))
    a.imshow(img_of(i, train_df))
    a.axis("off")
    a.set_title(f"{mat}$\\to${train_df.at[i, 'bin']}\n({train_df.at[i, 'source']})", fontsize=5.6, linespacing=1.15)
fig.tight_layout(pad=0.2, w_pad=0.2)
fig.savefig(FIG / "fig_data.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)


# ------------------------------------------------------------------ tables
def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def gar_recall(summary):
    cm = np.asarray(summary["test_confusion_matrix_rows_true_cols_pred"])
    return cm[2, 2] / cm[2].sum()


S = {k: load_json(ABL / f"{k}_summary.json") for k in
     ["B1_hier_sqrt", "A1_hier_sqrt_gate", "C1_hier_resse", "D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2",
      "D2_plain_v2", "D2_plain_v2_s1", "D2_plain_v2_s2"]}
A0 = load_json(ROOT / "results/final/hierarchical_summary.json")
SVM = load_json(ROOT / "results/svm_summary.json")
RES = load_json(ROOT / "results/resnet18_summary.json")
preds = dict(np.load(ROOT / "results/compare/test_predictions.npz"))
yy = preds["y"]


def recall_from_pred(p):
    return float(((p == 2) & (yy == 2)).sum() / (yy == 2).sum())


seedc = load_json(ROOT / "results/compare/seed_compare.json")
prior = load_json(ROOT / "results/compare/prior_only.json")["runs"]


def ms(vals, nd=3):
    v = np.asarray(vals, dtype=float)
    return f"{v.mean():.{nd}f}$\\pm${v.std(ddof=1):.{nd}f}"


d1 = ["D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2"]
d2 = ["D2_plain_v2", "D2_plain_v2_s1", "D2_plain_v2_s2"]
d1_acc, d1_f1 = seedc["arms"]["D1 (v2 hierarchical)"]["acc"], seedc["arms"]["D1 (v2 hierarchical)"]["f1"]
d2_acc, d2_f1 = seedc["arms"]["D2 (v2 plain control)"]["acc"], seedc["arms"]["D2 (v2 plain control)"]["f1"]
pr_acc = [prior[k]["test"]["prior_acc"] for k in d1]
pr_f1 = [prior[k]["test"]["prior_f1"] for k in d1]
pr_rec = [prior[k]["test"]["prior_garbage_recall"] for k in d1]

rows = [
    ("HOG+HSV+SVM (baseline)", "--", fmt(SVM["test_bin_acc"]), fmt(SVM["test_bin_macro_f1"]), fmt(recall_from_pred(preds["SVM"])), "--"),
    ("ResNet-18, ImageNet-pretrained", "11.3M", fmt(RES["test_bin_acc"]), fmt(RES["test_bin_macro_f1"]), fmt(recall_from_pred(preds["ResNet18"])), fmt(RES["test_mat_acc"])),
    (r"\midrule", None),
    ("Hierarchical CNN, first run (inverse-freq.\\ weights)", "1.21M", fmt(A0["test_bin_acc"]), fmt(A0["test_bin_macro_f1"]), fmt(recall_from_pred(preds["FirstFinal_Hier(A0)"])), fmt(A0["test_mat_acc"])),
    ("\\quad + $\\sqrt{\\text{inverse-freq.}}$ weights", "1.21M", fmt(S["B1_hier_sqrt"]["test_bin_acc"]), fmt(S["B1_hier_sqrt"]["test_bin_macro_f1"]), fmt(gar_recall(S["B1_hier_sqrt"])), fmt(S["B1_hier_sqrt"]["test_mat_acc"])),
    ("\\quad + gated, L2-regularised residual", "1.21M", fmt(S["A1_hier_sqrt_gate"]["test_bin_acc"]), fmt(S["A1_hier_sqrt_gate"]["test_bin_macro_f1"]), fmt(gar_recall(S["A1_hier_sqrt_gate"])), fmt(S["A1_hier_sqrt_gate"]["test_mat_acc"])),
    ("\\quad + Residual-SE blocks, avg+max pool", "1.38M", fmt(S["C1_hier_resse"]["test_bin_acc"]), fmt(S["C1_hier_resse"]["test_bin_macro_f1"]), fmt(gar_recall(S["C1_hier_resse"])), fmt(S["C1_hier_resse"]["test_mat_acc"])),
    ("\\quad + TrivialAugment, label smoothing \\textbf{(final, 3 seeds)}", "1.38M", "\\textbf{" + ms(d1_acc) + "}", "\\textbf{" + ms(d1_f1) + "}", ms([gar_recall(S[k]) for k in d1]), ms([S[k]["test_mat_acc"] for k in d1])),
    ("Plain CNN, same recipe, no rule path (3 seeds)", "1.24M", ms(d2_acc), ms(d2_f1), ms([gar_recall(S[k]) for k in d2]), ms([S[k]["test_mat_acc"] for k in d2])),
    ("Final model, prior-only (residual off; post hoc, 3 seeds)", "1.38M", ms(pr_acc), ms(pr_f1), ms(pr_rec), "same"),
]
lines = ["\\begin{tabular}{lrcccc}", "\\toprule",
         "Model & Params & Bin acc. & Macro-F1 & Garbage recall & Mat.\\ acc. \\\\", "\\midrule"]
for r in rows:
    if r[1] is None:
        lines.append(r[0])
    else:
        lines.append(" & ".join(r) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(TAB / "tab_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# data table
a = manifest.groupby(["split", "bin"]).size().unstack(fill_value=0)[["blue", "green", "garbage"]]
b = manifest.groupby(["source", "bin"]).size().unstack(fill_value=0).reindex(columns=["blue", "green", "garbage"], fill_value=0)
t = ["\\begin{tabular}{lrrrr}", "\\toprule", "Split / source & Blue & Green & Garbage & Total \\\\", "\\midrule"]
for sp in ("train", "val", "test"):
    r = a.loc[sp]
    t.append(f"{sp} & {r['blue']} & {r['green']} & {r['garbage']} & {int(r.sum())} \\\\")
t.append("\\midrule")
for s, name in (("trashnet", "TrashNet"), ("taco", "TACO crops"), ("kaggle", "Kaggle organic")):
    r = b.loc[s]
    t.append(f"{name} & {r['blue']} & {r['green']} & {r['garbage']} & {int(r.sum())} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
(TAB / "tab_data.tex").write_text("\n".join(t) + "\n", encoding="utf-8")
print("assets written")



