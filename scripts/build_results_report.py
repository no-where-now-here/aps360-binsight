"""Generate 03_final_report/实验结果完整记录与分析.md from the result files.

All tables are computed from results/**/*.json and results/compare/*.npz so nothing is typed by hand.
The narrative sits in TEMPLATE below.  Re-run after new experiments:

    python scripts/build_results_report.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "03_final_report" / "实验结果完整记录与分析.md"
R = ROOT / "results"
ABL = R / "ablation"
BINS = ["Blue", "Green", "Garbage"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def f3(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def sgn(x):
    return f"{x:+.3f}"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def cm_from(y, p):
    m = np.zeros((3, 3), dtype=int)
    for t, q in zip(y, p):
        m[t, q] += 1
    return m


def per_class(cm):
    cm = np.asarray(cm)
    out = []
    for c in range(3):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        r = tp / max(tp + fn, 1)
        p = tp / max(tp + fp, 1)
        f = 2 * p * r / max(p + r, 1e-12)
        out.append((p, r, f))
    return out


# ------------------------------------------------------------------ data
S = {
    "M0": load(R / "hierarchical_summary.json"),
    "SVM": load(R / "svm_summary.json"),
    "RES": load(R / "resnet18_summary.json"),
    "A0": load(R / "final/hierarchical_summary.json"),
    "P0": load(R / "final/plain_summary.json"),
}
ABL_IDS = ["B2_hier_noweight", "B1_hier_sqrt", "A1_hier_sqrt_gate", "C1_hier_resse", "D1_hier_v2",
           "D1_hier_v2_s1", "D1_hier_v2_s2", "D2_plain_v2", "D2_plain_v2_s1", "D2_plain_v2_s2",
           "E1_hier_v2_nols", "E2_hier_v2_nose"]
for k in ABL_IDS:
    S[k] = load(ABL / f"{k}_summary.json")

preds = dict(np.load(R / "compare/test_predictions.npz"))
Y = preds["y"]
CM = {}
CM["SVM"] = np.asarray(S["SVM"]["confusion_matrix"])
CM["RES"] = cm_from(Y, preds["ResNet18"])
CM["A0"] = cm_from(Y, preds["FirstFinal_Hier(A0)"])
for k in ABL_IDS:
    CM[k] = np.asarray(S[k]["test_confusion_matrix_rows_true_cols_pred"])

paired = load(R / "compare/paired_test.json")
seedc = load(R / "compare/seed_compare.json")
prior = load(R / "compare/prior_only.json")
manifest = pd.read_csv(ROOT / "data/processed/manifest.csv")

DESC = {
    "M0": "期中分层 CNN（Progress 版，Adam，`inv` 权重，λ=0.5，batch 32）",
    "SVM": "HOG+HSV → PCA256 → RBF-SVM（train+val 重训）",
    "RES": "ResNet-18 ImageNet 预训练（先冻结 4 轮再轻量微调）",
    "A0": "第一次 Final：分层 CNN，`inv` 权重，基础增强，无约束残差",
    "P0": "第一次 Final：Plain CNN（同主干，无规则头）",
    "B2_hier_noweight": "B2：分层，不加类别权重（旁支）",
    "B1_hier_sqrt": "B1：分层，`sqrt` 权重",
    "A1_hier_sqrt_gate": "A1：B1 + 门控残差 + L2(0.05)",
    "C1_hier_resse": "C1：A1 + Residual-SE + avg/max 池化",
    "D1_hier_v2": "D1（种子 0）：C1 + TrivialAugment/RandomErasing + label smoothing 0.05",
    "D1_hier_v2_s1": "D1 种子 1",
    "D1_hier_v2_s2": "D1 种子 2",
    "D2_plain_v2": "D2（种子 0）：D1 去掉规则头（Plain）",
    "D2_plain_v2_s1": "D2 种子 1",
    "D2_plain_v2_s2": "D2 种子 2",
    "E1_hier_v2_nols": "E1：D1 去掉 label smoothing",
    "E2_hier_v2_nose": "E2：D1 去掉 Residual-SE 与 avg/max 池化",
}
ORDER = ["M0", "SVM", "RES", "P0", "A0"] + ABL_IDS


def src(s, name):
    return s.get("test_per_source_bin_acc", {}).get(name)


# ------------------------------------------------------------------ tables
def t_master():
    rows = ["| ID | 配置 | 参数量 | 最佳轮 / 实际轮 | 验证 acc | 验证宏 F1 | **测试 acc** | **测试宏 F1** | 材质 acc | TACO | TrashNet | Kaggle |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ORDER:
        s = S[k]
        params = s["params"]
        params = f"{params/1e6:.2f}M" if isinstance(params, (int, float)) else "-"
        be = s.get("best_epoch")
        ran = s.get("epochs_ran")
        ep = "-" if be is None else (f"{be} / {ran}" if ran else f"{be}")
        rows.append(
            f"| {k} | {DESC[k]} | {params} | {ep} | {f3(s.get('val_bin_acc'))} | {f3(s.get('val_bin_macro_f1'))} | "
            f"**{f3(s['test_bin_acc'])}** | **{f3(s['test_bin_macro_f1'])}** | {f3(s.get('test_mat_acc'))} | "
            f"{f3(src(s,'taco'))} | {f3(src(s,'trashnet'))} | {f3(src(s,'kaggle'))} |"
        )
    return "\n".join(rows)


def t_perclass():
    rows = ["| ID | Blue P / R / F1 | Green P / R / F1 | Garbage P / R / F1 | Garbage 召回（Wilson 95% CI） | Blue→Garbage 误判 | Garbage→Blue 漏判 |",
            "|---|---|---|---|---|---:|---:|"]
    for k in ["SVM", "RES", "A0"] + ABL_IDS:
        cm = CM[k]
        pc = per_class(cm)
        g_tp, g_n = int(cm[2, 2]), int(cm[2].sum())
        lo, hi = wilson(g_tp, g_n)
        cells = [" / ".join(f"{v:.3f}" for v in pc[c]) for c in range(3)]
        rows.append(f"| {k} | {cells[0]} | {cells[1]} | {cells[2]} | {g_tp}/{g_n} = {g_tp/g_n:.3f} [{lo:.2f}, {hi:.2f}] | "
                    f"{int(cm[0,2])}/{int(cm[0].sum())} | {int(cm[2,0])}/{g_n} |")
    return "\n".join(rows)


def t_confusions():
    out = []
    for k in ["SVM", "RES", "A0", "B2_hier_noweight", "B1_hier_sqrt", "A1_hier_sqrt_gate", "C1_hier_resse",
              "D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2", "D2_plain_v2", "D2_plain_v2_s1", "D2_plain_v2_s2",
              "E1_hier_v2_nols", "E2_hier_v2_nose"]:
        m = CM[k]
        out.append(f"| {k} | {m[0,0]} / {m[0,1]} / {m[0,2]} | {m[1,0]} / {m[1,1]} / {m[1,2]} | {m[2,0]} / {m[2,1]} / {m[2,2]} |")
    return ("| ID | 真 Blue → 预测 Blue / Green / Garbage | 真 Green → 预测 Blue / Green / Garbage | 真 Garbage → 预测 Blue / Green / Garbage |\n"
            "|---|---|---|---|\n" + "\n".join(out))


def t_source():
    t = manifest[manifest.split == "test"]
    n = t.groupby("source").size().to_dict()
    ab = {s: float((g.bin == "blue").mean()) for s, g in t.groupby("source")}
    ag = {s: float((g.bin == "green").mean()) for s, g in t.groupby("source")}
    rows = ["| 模型 | TACO（n=%d） | TrashNet（n=%d） | Kaggle（n=%d） |" % (n["taco"], n["trashnet"], n["kaggle"]), "|---|---:|---:|---:|"]
    rows.append(f"| 基线：永远预测 Blue | {ab['taco']:.3f} | {ab['trashnet']:.3f} | {ab['kaggle']:.3f} |")
    rows.append(f"| 基线：永远预测 Green | {ag['taco']:.3f} | {ag['trashnet']:.3f} | {ag['kaggle']:.3f} |")
    for k in ["SVM", "RES", "A0"] + ABL_IDS:
        s = S[k]
        rows.append(f"| {k}（完整） | {f3(src(s,'taco'))} | {f3(src(s,'trashnet'))} | {f3(src(s,'kaggle'))} |")
    for k in ["A0"] + [x for x in ABL_IDS if "plain" not in x]:
        ps = prior["runs"]["A0_hier_orig" if k == "A0" else k]["test"]["prior_per_source"]
        rows.append(f"| {k}（prior-only） | {f3(ps.get('taco'))} | {f3(ps.get('trashnet'))} | {f3(ps.get('kaggle'))} |")
    return "\n".join(rows)


def t_seeds():
    a = seedc["arms"]
    rows = ["| 方案 | 种子 0 | 种子 1 | 种子 2 | 均值 ± sd |", "|---|---|---|---|---|"]
    for name, key in (("D1 分层 v2", "D1 (v2 hierarchical)"), ("D2 Plain v2", "D2 (v2 plain control)")):
        s = a[key]
        acc, f1 = s["acc"], s["f1"]
        rows.append(f"| {name}：测试 acc | " + " | ".join(f"{x:.4f}" for x in acc) + f" | {s['acc_mean']:.4f} ± {s['acc_sd']:.4f} |")
        rows.append(f"| {name}：测试宏 F1 | " + " | ".join(f"{x:.4f}" for x in f1) + f" | {s['f1_mean']:.4f} ± {s['f1_sd']:.4f} |")
    # prior-only for D1
    pa = [prior["runs"][k]["test"]["prior_acc"] for k in ("D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2")]
    pf = [prior["runs"][k]["test"]["prior_f1"] for k in ("D1_hier_v2", "D1_hier_v2_s1", "D1_hier_v2_s2")]
    rows.append("| D1 prior-only：测试 acc | " + " | ".join(f"{x:.4f}" for x in pa) + f" | {np.mean(pa):.4f} ± {np.std(pa, ddof=1):.4f} |")
    rows.append("| D1 prior-only：测试宏 F1 | " + " | ".join(f"{x:.4f}" for x in pf) + f" | {np.mean(pf):.4f} ± {np.std(pf, ddof=1):.4f} |")
    rows.append(f"| SVM（确定性） | {a['SVM (deterministic)']['acc'][0]:.4f} / {a['SVM (deterministic)']['f1'][0]:.4f} | | | |")
    rows.append(f"| ResNet-18（单种子） | {a['ResNet-18 (single seed)']['acc'][0]:.4f} / {a['ResNet-18 (single seed)']['f1'][0]:.4f} | | | |")
    return "\n".join(rows)


def pair_row(label, r):
    return (f"| {label} | {r['acc_A']:.3f} vs {r['acc_B']:.3f} | {sgn(r['acc_diff'])} [{r['acc_diff_ci95'][0]:+.3f}, {r['acc_diff_ci95'][1]:+.3f}] | "
            f"{r['discordant_A_only']} / {r['discordant_B_only']} | {r['mcnemar_p']:.4f} | "
            f"{r['f1_A']:.3f} vs {r['f1_B']:.3f} | {sgn(r['f1_diff'])} [{r['f1_diff_ci95'][0]:+.3f}, {r['f1_diff_ci95'][1]:+.3f}] |")


PH = ("| 比较（A − B） | acc（A vs B） | acc 差 [95% CI] | 仅 A 对 / 仅 B 对 | McNemar p | 宏 F1（A vs B） | F1 差 [95% CI] |\n"
      "|---|---|---|---|---:|---|---|\n")


def t_pairs_main():
    rows = []
    names = {("D1_hier_v2", "SVM"): "D1(种子0) − SVM", ("D1_hier_v2", "ResNet18"): "D1(种子0) − ResNet-18",
             ("D1_hier_v2", "D2_plain_v2"): "D1(种子0) − D2(种子0)", ("D1_hier_v2", "FirstFinal_Hier(A0)"): "D1(种子0) − A0",
             ("FirstFinal_Hier(A0)", "SVM"): "A0 − SVM"}
    for r in paired["pairs"]:
        rows.append(pair_row(names[(r["A"], r["B"])], r))
    return PH + "\n".join(rows)


def t_pairs_seed():
    rows = []
    for r in seedc["d1_minus_svm_per_seed"]:
        rows.append(pair_row(f"{r['seed']} − SVM", r))
    for r in seedc["d1_minus_d2_per_seed"]:
        rows.append(pair_row(f"D1 − D2（{r['seed']}）", r))
    nm = {"E1_hier_v2_nols": "D1(种子0) − E1", "E2_hier_v2_nose": "D1(种子0) − E2"}
    for r in seedc["gap_fill_vs_d1"]:
        rows.append(pair_row(nm[r["B"]], r))
    return PH + "\n".join(rows)


def t_prior():
    rows = ["| ID | 测试 acc：完整 → prior-only | 测试宏 F1：完整 → prior-only | 验证 acc：完整 → prior-only | Garbage 召回：完整 → prior-only |", "|---|---|---|---|---|"]
    for k, r in prior["runs"].items():
        t, v = r["test"], r["val"]
        rows.append(f"| {k} | {t['full_acc']:.3f} → **{t['prior_acc']:.3f}** ({t['prior_acc']-t['full_acc']:+.3f}) | "
                    f"{t['full_f1']:.3f} → {t['prior_f1']:.3f} ({t['prior_f1']-t['full_f1']:+.3f}) | "
                    f"{v['full_acc']:.3f} → {v['prior_acc']:.3f} | {t['full_garbage_recall']:.3f} → {t['prior_garbage_recall']:.3f} |")
    return "\n".join(rows)


def t_prior_pairs():
    rows = []
    for p in prior["pairs"]:
        lab = f"{p['run']}：prior-only − {'SVM' if p['kind']=='prior vs SVM' else '完整模型'}"
        rows.append(pair_row(lab, p))
    return PH + "\n".join(rows)


def t_data():
    m = manifest
    a = m.groupby(["split", "bin"]).size().unstack(fill_value=0)[["blue", "green", "garbage"]]
    a["合计"] = a.sum(axis=1)
    rows = ["| 划分 | Blue | Green | Garbage | 合计 |", "|---|---:|---:|---:|---:|"]
    for sp in ("train", "val", "test"):
        r = a.loc[sp]
        rows.append(f"| {sp} | {r['blue']} | {r['green']} | {r['garbage']} | {r['合计']} |")
    b = m.groupby(["source", "bin"]).size().unstack(fill_value=0).reindex(columns=["blue", "green", "garbage"], fill_value=0)
    rows2 = ["| 来源 | Blue | Green | Garbage | 合计 |", "|---|---:|---:|---:|---:|"]
    for s, r in b.iterrows():
        rows2.append(f"| {s} | {r['blue']} | {r['green']} | {r['garbage']} | {r.sum()} |")
    c = m[m.split == "test"].groupby(["source", "bin"]).size().unstack(fill_value=0).reindex(columns=["blue", "green", "garbage"], fill_value=0)
    rows3 = ["| 测试集来源 | Blue | Green | Garbage | 合计 |", "|---|---:|---:|---:|---:|"]
    for s, r in c.iterrows():
        rows3.append(f"| {s} | {r['blue']} | {r['green']} | {r['garbage']} | {r.sum()} |")
    d = m.groupby(["material", "bin"]).size().unstack(fill_value=0).reindex(columns=["blue", "green", "garbage"], fill_value=0)
    rows4 = ["| 材质 | →Blue | →Green | →Garbage |", "|---|---:|---:|---:|"]
    for s, r in d.iterrows():
        rows4.append(f"| {s} | {r['blue']} | {r['green']} | {r['garbage']} |")
    return "\n".join(rows), "\n".join(rows2), "\n".join(rows3), "\n".join(rows4)


TEMPLATE = r"""# BinSight 实验结果完整记录与分析

> 本文件由 `scripts/build_results_report.py` 根据 `results/` 下的 JSON / 预测文件自动生成表格，解读文字为人工撰写。
> 所有数字均可在 `results/` 中复核。若有新实验，重新运行脚本即可刷新表格（解读文字需要同步检查）。

**读者须知（三个口径）**

1. 除非特别说明，"测试集"指内部测试集，共 660 张（`data/processed/manifest.csv` 中 `split == test`）。
2. 表中的"测试 acc / 宏 F1"来自训练脚本在 GPU（混合精度 AMP）上的评估；第 5、6、7 节的统计检验与多种子汇总来自 CPU fp32 重新推理。两者最多相差 1 张图（0.15 个百分点），例如 D2 种子 0 的准确率是 0.850（GPU）与 0.8485（CPU）。
3. 单种子、660 张测试集：accuracy 的标准误约 1.2 个百分点；Garbage 只有 44 张，所有与 Garbage 有关的指标（召回、F1、宏 F1）噪声都很大。

---

## 0. 一页总结

| # | 发现 | 证据强度 |
|---|---|---|
| 1 | 第一次 Final 的分层模型（0.770 / 宏 F1 0.672）显著低于 SVM（0.859 / 0.687，McNemar p<1e-6）。**主要原因是 `inv` 类别权重过激**：只把权重换成 `sqrt`（B1），准确率直接升到 0.852，Blue→Garbage 误判从 102 降到 40。 | 强（效应 8 个点，远大于种子波动 1.7 个点；但 A0 与 B1 的种子未控制） |
| 2 | **改进后的完整模型与 SVM 准确率持平，不是"超过"。** D1 三个种子的测试 acc 为 0.889 / 0.867 / 0.856，均值 0.871 ± 0.017；相对 SVM（0.859）为 +3.0 / +0.8 / −0.3 个点，只有种子 0 显著（p=0.045）。 | 强（三个种子） |
| 3 | **宏 F1 稳定高于 SVM**：D1 三个种子分别为 0.759 / 0.742 / 0.709（SVM 0.687），差为 +7.2 / +5.4 / +2.1；但只有种子 0 的 95% CI 完全在 0 之上。主要来自 Garbage 召回（D1 约 0.45，SVM 0.25）。 | 中（方向一致，显著性不足） |
| 4 | **"关掉残差、只用材质→规则先验"（prior-only）的准确率在全部 10 个分层 checkpoint 上都不低于完整模型，且在三个 D1 种子上都高于 SVM**（0.912 / 0.896 / 0.888 对 0.859；种子 0、1 显著，种子 2 边缘，p=0.059）。代价是 Garbage 召回几乎减半（约 0.22）、宏 F1 不再占优。这是一个事后诊断变体，不是预先设定的主模型。 | 强（准确率）；说明的是"准确率与 Garbage 召回之间的取舍" |
| 5 | **规则头相对于同配方 Plain 模型的优势没有复现。** D1 − D2：+4.1（p=0.0007）/ −1.4 / −1.4 个点；三个种子均值 0.871 对 0.866。宏 F1 同样没有差别（0.737 对 0.741）。 | 强（三个种子） |
| 6 | **门控 + L2、Residual-SE + 双池化、TrivialAugment、label smoothing 的额外收益都在种子波动之内，无法单独归因。** D1 的种子范围是 0.856–0.889，E1（去 label smoothing，0.856）与 E2（去 SE/双池化，0.867）都落在这个范围里。 | 强（缺乏证据，而非证明无效） |
| 7 | **瓶颈是材质识别，不是规则结构。** 若材质完全识别正确，硬规则在测试集上准确率 0.965、宏 F1 0.885；D1 的材质准确率只有约 0.78（"other" 的 F1 仅 0.44）。 | 强（可直接计算） |
| 8 | **ResNet-18（0.905 / 0.811）仍是全场最强**，Garbage 召回 0.705；D1 相对它宏 F1 低 5.2 个点（CI 不含 0）。 | 中（ResNet 仅单种子） |
| 9 | **各数据源的准确率本身信息量有限**：TrashNet 全预测 Blue 就有 0.947，TACO 全预测 Blue 就有 0.782；Kaggle 全预测 Green 就是 1.000。必须结合 Garbage 召回/宏 F1 看。 | 强（可直接计算） |
| 10 | **真正的泛化证据（手机 held-out 集）尚未采集**；内部测试集上的所有比较都有选择偏差风险。 | — |

---

## 1. 实验设置

### 1.1 数据

数据来自 TrashNet、TACO、Kaggle 家庭垃圾图（经 pHash 去重、CLIP 过滤；见 `scripts/clean_data.py`），按组划分为 train / val / test。三个类别（bin）与七种材质（material）：

@@T_DATA@@

@@T_DATA_SRC@@

@@T_DATA_TESTSRC@@

材质到 bin 的对应关系（训练+验证+测试全部图像）：

@@T_DATA_MAT@@

**读这些表可以得到的事实：**

- **来源与类别严重混淆**：Kaggle 全部是 Green（1078 张），TrashNet 几乎全是 Blue（2362 / 2499），TACO 是最杂乱的室外场景且 Garbage 占比最高（181 / 842）。模型可以靠"这张图像是哪个数据集的风格"得到不少准确率，而不一定真正理解材质。
- **Garbage 主要来自两处**：`other` 材质（161 张，100% 是 Garbage）和 `plastic` 里的一部分（150 张，占塑料的 15%），另有 7 张玻璃。后两者无法通过"材质"区分，这是规则路径的结构性限制（见第 8 节）。
- **测试集 68.3% 是 Blue**（451 / 660），全预测 Blue 即可得 0.683；Garbage 只有 44 张（TACO 24、TrashNet 20）。

### 1.2 训练配方

| 项目 | 期中（M0） | ResNet-18 | 第一次 Final（A0 / P0） | 改进 + 消融（B/A/C/D/E） |
|---|---|---|---|---|
| 优化器 | Adam，lr 1e-3，余弦 | Adam，先冻结 4 轮（lr 1e-3）再轻量微调 | AdamW，lr 1e-3，wd 1e-4，余弦，梯度裁剪 5 | 同左 |
| batch | 32 | 32 | 64 | 64 |
| 损失 | CE(bin) + 0.5·CE(material)，`inv` 权重 | 同左 | CE(bin) + λ·CE(material)，λ 前 5 轮 1.5、之后 0.75；`inv` 权重 | 同左，权重/label smoothing 按实验而变 |
| 增强 | 基础增强（见脚本） | 基础增强（见脚本） | RandomResizedCrop(0.6–1)、翻转、旋转 15°、ColorJitter | `base`；v2 为 RandomResizedCrop(0.5–1)、翻转、TrivialAugmentWide、RandomErasing(p=0.25) |
| 轮数 / 早停 | 见 `scripts/train_models.py`（脚本示例为 12 轮） | 见 `scripts/train_resnet_fast.py` | 40 轮，耐心 10，按验证宏 F1 选 checkpoint | 同左 |
| 精度 / 设备 | — | — | RTX 5050 Laptop，AMP | 同左，图片缓存在内存、`num_workers=0`、逐个运行、降温等待 |
| 随机种子 | 未设 | 未设 | **未设** | 种子 0 的实验为**未设种子**的单次运行；新增的 `s1`、`s2` 设了种子 1、2 |

分层模型结构：骨干 → 材质头（softmax）→ 可学习规则矩阵 R（7×3，每行 softmax）→ log 先验；另有修正头（correction），`bin_logits = log(prior) + correction`（`--gate` 时为 `g(h)·correction`，`--corr-l2` 对修正量加 L2）。`prior-only` 指推理时丢掉修正项，只取 `argmax(log prior)`。Plain 模型使用相同骨干，bin 头直接输出三类，无规则路径。

### 1.3 评价指标与统计方法

- **bin acc**、**宏 F1**（三类 F1 的平均，对少数类 Garbage 更敏感）、**材质 acc**（七类）、分来源 bin acc。
- **配对 bootstrap**：对 660 张测试图重抽样 10000 次（宏 F1 用 2500 次），得到两个模型指标差的 95% 区间。
- **McNemar 精确检验**：对两个模型"一个对、一个错"的图片做二项检验。
- **Wilson 区间**：用于小样本召回（如 Garbage 44 张）。
- 同一对比较在不同表中的 bootstrap 区间末位可能略有差异（每次重抽样的随机数不同），不影响结论。
- 所有 p 值未做多重比较校正；而且每个配置只有 1–3 个种子，种子之间的波动**没有**包含在 bootstrap 区间里。因此测试集上的 p 值偏乐观。

---

## 2. 全部结果总表

@@T_MASTER@@

**阅读提示**

- 验证集用于选 checkpoint；"最佳轮 / 实际轮"中的最佳轮不是测试集选的。
- A0 / P0 / M0 / ResNet-18 没有 `prior-only` 栏，是因为总表只列训练脚本写入 JSON 的字段；A0 的 prior-only 结果见第 6 节。
- 期中模型（M0）的配方与 Final 不同（见 1.2），不能与后面的消融直接比较；它只说明期中结果有多弱（材质 acc 仅 0.462）。

### 2.1 各类别的精确率 / 召回 / F1 与误判

@@T_PERCLASS@@

### 2.2 混淆矩阵（行为真实类别，列为预测类别）

@@T_CONF@@

---

## 3. 逐项实验记录与解读

### 3.1 基线

**HOG+HSV+SVM**（`scripts/train_baseline_svm.py`）：HOG（1764 维）与 HSV 直方图（512 维）拼接，PCA 256，RBF SVM，`class_weight="balanced"`，C=1、gamma=1e-3 由验证集宏 F1 网格选出，**最终在 train+val 上重训**。测试 acc 0.859、宏 F1 0.687。Blue 召回 0.920，Green 0.855，**Garbage 只有 0.250（11/44）**；Blue→Garbage 误判只有 12/451。它的准确率高主要因为很保守地预测 Blue。TrashNet 0.957（接近全预测 Blue 的 0.947），TACO 0.556。

**ResNet-18（预训练）**：测试 acc 0.905、宏 F1 0.811、材质 acc 0.835，Garbage 召回 0.705，TACO 0.718。它是本项目里的"上限"参照，验证与测试表现一致（验证 0.906 / 0.815）。

### 3.2 期中与第一次 Final

**M0（期中分层 CNN）**：0.682 / 0.557，材质 acc 0.462。最佳轮为第 5 轮。材质识别很弱，是后续改进的起点。

**A0 / P0（第一次 Final）**：A0 为 0.770 / 0.672（材质 acc 0.683），P0 为 0.736 / 0.652（材质 0.653）。A0 比 P0 高 3.4 个点，当时被解读为"规则头有用"；第 5 节的多种子结果表明这一解读不可靠（至少在更好的配方下不成立）。
A0 的最大问题是 **Blue→Garbage 误判高达 102/451（22.6%）**，Garbage 精确率只有 0.196；它的 Garbage 召回很高（0.636），但是靠大量误报换来的。TACO 准确率只有 0.331，不到全预测 Blue（0.782）的一半。
把 A0 的修正项关掉（prior-only），准确率反而升到 0.873（TACO 0.766），这是后续所有改进的出发点（第 6 节）。

### 3.3 消融阶梯（每一行只改一件事；种子 0，未设种子）

- **B2（不加权）**：acc 0.876（该阶段最高）、宏 F1 0.622（最低）。混淆矩阵 `[[430,21,0],[19,146,0],[34,8,2]]`：模型几乎从不预测 Garbage（Garbage 召回 2/44 = 0.045）。结论：**权重是用准确率换少数类召回的杠杆**，不加权就等于放弃 Garbage。
- **B1（`inv`→`sqrt`）**：acc 0.770→0.852，宏 F1 0.672→0.714，TACO 0.331→0.589，Blue→Garbage 102→40，Garbage 召回 0.455。这是整个阶梯里**最大、也最干净的一步**（只改了权重）。
- **A1（B1 + 门控 + L2）**：acc 0.855、宏 F1 0.701。与 B1 的差（+0.3、−1.3 个点）在噪声内。prior-only 升到 0.895。结论：约束残差让先验更干净，但没有可检测的收益。
- **C1（A1 + Residual-SE + 双池化，仍用基础增强）**：acc 0.850、宏 F1 0.668，材质 acc 0.673。第 14 轮达到最佳、第 24 轮早停，说明更强的主干在弱增强下**更早过拟合**，没有带来好处。
- **D1（C1 + TrivialAugment/RandomErasing + label smoothing）**：三个种子 0.889 / 0.867 / 0.856，宏 F1 0.759 / 0.742 / 0.709，材质 acc 0.780 / 0.780 / 0.736。**材质 acc 相比 C1 的 0.673 提升明显**，bin 层面的提升则在种子波动之内。
- **D2（D1 去掉规则头）**：0.8485 / 0.8803 / 0.8697，宏 F1 0.714 / 0.754 / 0.754，材质 acc 0.780 / 0.774 / 0.791。**与 D1 无差异。**

**重要提醒（避免过度解读）**：B1 的宏 F1（0.714）与 D1 种子 2 的 0.709 几乎相同；B1 的 acc（0.852）也落在 D1 的种子范围之外仅 0.004。也就是说，**从 B1 到 D1 叠加的所有组件（门控、SE、双池化、强增强、label smoothing）合起来带来的 bin 层面收益，大约是 +2 个点，与种子标准差（约 1.7 个点）相当**，而 B1 只有一个种子。较有把握的是它们对**材质识别**的帮助（见 3.4）。

### 3.4 缺口消融（E1 / E2，种子 0）

- **E1（D1 去掉 label smoothing）**：0.856 / 0.732 / 材质 0.785。与 D1 种子 0 相比低 3.3 个点（p=0.0013），但**与 D1 种子 2（0.856）完全相同**。因为 D1 种子 0 是三个种子里最好的一个，拿它做对照会高估差异。
- **E2（D1 去掉 Residual-SE 与 avg/max 池化）**：0.867 / 0.728 / 材质 **0.714**。准确率与 D1 的种子 1（0.867）相同。材质 acc（0.714）明显低于 D1 的 0.736–0.780，与 B1 的 0.715 一样。

**对材质 acc 的汇总（测试集，七类）**：

| 配置 | 主干 | 增强 | 材质 acc |
|---|---|---|---|
| B1 | 基础 | 基础 | 0.715 |
| A1 | 基础 | 基础 | 0.709 |
| C1 | Res-SE + 双池化 | 基础 | 0.673 |
| E2 | 基础 | 强（v2） | 0.714 |
| D1（3 种子） | Res-SE + 双池化 | 强（v2） | 0.780 / 0.780 / 0.736 |
| E1 | Res-SE + 双池化 | 强（无 LS） | 0.785 |
| D2（3 种子） | Res-SE + 双池化 | 强（v2） | 0.780 / 0.774 / 0.791 |

**观察**：只有"更强主干 **和** 强增强"同时具备，材质 acc 才升到 0.74–0.79；单独换主干（C1）或单独换增强（E2）都停在 0.67–0.72。这是一个**提示性的交互效应**（每个格子只有 1 个种子，需要谨慎）。label smoothing 对材质 acc 没有可见作用（E1 0.785）。

---

## 4. 种子复现

@@T_SEEDS@@

**要点**

- D1 与 D2 的三个种子均值几乎一样；种子之间的标准差约 1.6–1.7 个点（acc）、2.3–2.6 个点（宏 F1），**大于**多数阶梯中相邻两步的差。
- D1 的三个种子里，种子 0 最好、种子 2 最差，范围 3.3 个点。原先写入文档的 D1 = 0.889 是三个种子中最乐观的一个。
- D1 种子 2 在第 28 轮早停（最佳第 18 轮），D2 种子 0 在第 34 轮早停（最佳第 24 轮），其余四次跑满 40 轮。早停点本身也有较大波动。

---

## 5. 统计检验（配对 bootstrap + McNemar）

### 5.1 主要两两比较（种子 0 的 D1 / D2）

@@T_PAIRS_MAIN@@

### 5.2 种子级检验与缺口消融

@@T_PAIRS_SEED@@

**解读**

- **A0 − SVM**：−8.9 个点（p≈9e-7），第一次 Final 显著低于 SVM；宏 F1 差 −1.5（CI 跨 0），两者的宏 F1 其实相近。
- **D1 − SVM**：准确率只有种子 0 显著；**三个种子都不稳健**。宏 F1 三个种子都为正，但 CI 下限依次为 +0.018、−0.003、−0.032，种子 1、2 的区间跨 0。
- **D1 − ResNet-18**：准确率 −1.5 个点（p=0.30，不显著），宏 F1 −5.2 个点（CI [−9.9, −0.6]，显著）。
- **D1 − D2**：种子 0 显著为正，种子 1、2 方向相反且不显著。**把三次平均起来，规则头没有可检测的优势。**
- **E1 / E2**：因为用的是 D1 的最好种子做对照，p 值明显偏小，**不能当作"label smoothing 有效"或"SE/双池化有效"的证据**。

---

## 6. prior-only 分析（最重要的补充发现）

prior-only：推理时关掉修正项，只用 `argmax(log softmax(material) · R)`。对 10 个分层 checkpoint 都在验证集和测试集上算了一遍（`scripts/prior_only_analysis.py`）。

@@T_PRIOR@@

**配对检验**

@@T_PRIOR_PAIRS@@

**观察**

1. **准确率**：prior-only 在测试集上全部 10 个 checkpoint 都不低于完整模型（B2 持平，其余提高 0.8–10.3 个点）；在**验证集**上 9/10 也更高（唯一例外 B2，差 0.5 个点）。因此"应该选 prior-only"不是只看测试集得到的结论。
2. **相对 SVM**：D1 三个种子的 prior-only 准确率比 SVM 高 +5.3 / +3.6 / +2.9 个点，p = 0.0002 / 0.016 / 0.059；E1、E2、A1 的 prior-only 也都比 SVM 高 +3.5–4.7 个点（B1 为 +2.4，p=0.105，不显著）。**这是整个项目里最稳定的"超过 SVM"的证据（针对准确率）。**
3. **宏 F1 与 Garbage 召回**：prior-only 的宏 F1 与 SVM 无显著差别（上表所有相关 95% CI 都跨 0）。在 D1 三个种子上，prior-only 的 Garbage 召回只有 0.16–0.27，而完整模型为 0.36–0.52，约为完整模型的一半。
4. **含义**：修正项（residual）把预测推向 Garbage，增加了 Garbage 召回和宏 F1，同时牺牲了 Blue 的准确率。完整模型和 prior-only 其实是**同一条"准确率—Garbage 召回"曲线上的两个工作点**。选哪个取决于任务的代价：垃圾分拣更怕把可回收物当垃圾（降低 Blue→Garbage），还是更怕漏掉真垃圾。
5. **事后性质**：prior-only 是看过结果之后才考虑的变体，不是预先设定的主模型；虽然验证集也支持它，仍应在手机 held-out 集上单独验证后再写入主结论。

---

## 7. 按数据来源分析

@@T_SOURCE@@

**观察**

- **TrashNet**：全预测 Blue 即 0.947；SVM、D1 都是 0.957，**几乎只比"全猜 Blue"高 1 个点**，这一栏几乎没有区分度。
- **TACO**：全预测 Blue 为 0.782。改进后的分层完整模型（B2 起）TACO 准确率在 0.51–0.66（A0 仅 0.331），**都低于"全猜 Blue"**，原因是它们更多地预测 Garbage（TACO 里 Garbage 占 19%）；prior-only 约为 0.69–0.78，其实是更接近"全猜 Blue"，**不代表更会识别 TACO 的垃圾**。因此 TACO 栏不能单独作为"泛化到真实场景"的证据。
- **Kaggle**：全预测 Green 为 1.000；D1 完整 0.944，prior-only 0.932。这部分来源与类别完全重合，模型准确率高也可能源自风格线索。
- **ResNet-18** 的 TACO（0.718）低于全猜 Blue 的 0.782，说明即便是预训练模型也并没有"解决"TACO；这个来源上应主要看 Garbage 的召回与精确率。

---

## 8. 材质识别瓶颈与规则矩阵

### 8.1 规则路径的理论上限

用训练集统计得到的硬规则（cardboard / glass / metal / paper / plastic → Blue，organic → Green，other → Garbage），若**材质完全识别正确**，测试集上：

| 指标 | 数值 |
|---|---:|
| bin 准确率 | **0.965** |
| 宏 F1 | **0.885** |
| Garbage 召回上限 | **0.523**（23 / 44，只有 `other` 能被识别为 Garbage） |

也就是说：
- 规则本身足够好，现实中与上限的差距（0.89 对 0.965）**来自材质识别不准**。
- **Garbage 召回的结构性上限约 52%**：测试集 44 张 Garbage 里 21 张是塑料（16）和玻璃（5），仅凭材质无法判定。要超过这个上限，必须依靠修正项或其他视觉线索，这正是 residual 的价值所在。

### 8.2 材质识别质量（D1 种子 0，测试集）

| 材质 | 样本数 | 召回 | 精确率 | F1 |
|---|---:|---:|---:|---:|
| cardboard | 74 | 0.851 | 0.887 | 0.869 |
| paper | 78 | 0.833 | 0.774 | 0.802 |
| plastic | 152 | 0.684 | 0.759 | 0.720 |
| metal | 82 | 0.634 | 0.693 | 0.662 |
| glass | 88 | 0.739 | 0.756 | 0.747 |
| organic | 163 | 0.945 | 0.875 | 0.909 |
| other | 23 | 0.522 | 0.387 | **0.444** |

对照 A0：metal F1 0.397、glass 0.612、plastic 0.629、`other` 0.364；D1 在所有材质上都有改善，其中 metal 的提升最大（0.397 → 0.662）。

**为什么对 bin 影响不大：** cardboard / paper / plastic / metal / glass 都映射到 Blue，这五类之间的混淆**不影响 bin 判定**。真正影响 bin 的是它们与 `organic`（→Green）、`other`（→Garbage）之间的混淆。`other` 只有 23 张测试图、精确率 0.387，是 Garbage 召回低的根源之一。

### 8.3 学到的规则矩阵 R（softmax 后，D1 种子 0）

| 材质 | Blue | Green | Garbage |
|---|---:|---:|---:|
| cardboard | 0.922 | 0.022 | 0.056 |
| paper | 0.806 | 0.119 | 0.076 |
| plastic | 0.897 | 0.022 | 0.081 |
| metal | 0.913 | 0.019 | 0.067 |
| glass | 0.930 | 0.017 | 0.053 |
| organic | 0.012 | 0.949 | 0.039 |
| other | 0.018 | 0.017 | 0.965 |

学到的矩阵与手工设定的硬规则一致（每行最大值在正确的 bin）；paper 的 Green 概率偏高（0.119）反映训练数据里 6 张 paper 被标成 Green。plastic 的 Garbage 概率只有 0.081，对应训练集中 112 / 712 的塑料为 Garbage，说明规则路径不会主动把塑料判成 Garbage。

---

## 9. 训练动态

- **不是过拟合，更像欠拟合/受增强抑制**：D1 种子 0 在最佳轮的训练 bin acc 为 0.880（带增强）、验证 0.903；训练材质 acc 0.706、验证 0.790。训练集指标是在增强后计算的，所以比验证集低是预期的；说明模型并没有记住训练集。
- **C1 与 D1 种子 2 提前早停**（C1 第 14 轮最佳 / 24 轮停；D1 种子 2 第 18 轮最佳 / 28 轮停；D2 种子 0 第 24 轮最佳 / 34 轮停）；其余运行最佳轮在 31–40 之间。余弦调度在第 40 轮降到 0，最佳轮靠近尾部是预期现象，不能据此判断"需要训练更多轮"。
- **验证与测试的差距**：D1 种子 0 验证 0.903 → 测试 0.889；种子 1 0.878 → 0.867；种子 2 0.887 → 0.856。验证集与测试集都是各 660 张左右，差距符合抽样波动。
- **损失权重的影响显著**：A0（`inv`）训练 bin acc 只有 0.784，而 B2（无权重）训练 acc 0.880；权重越大，训练集上的"准确率"越低（因为被迫为少数类付出准确率）。

---

## 10. 假设与结论对照

| 假设 | 证据 | 结论 |
|---|---|---|
| H1：第一次 Final 低于 SVM，主要因为 `inv` 权重过激 | A0→B1 只换权重 acc +8.2、F1 +4.2；Blue→Garbage 102→40；B2 说明去掉权重则几乎不预测 Garbage | **支持（强）** |
| H2：`sqrt` 权重是折中点 | B1 宏 F1 0.714 高于 B2 的 0.622；B1 acc 0.852 低于 B2 的 0.876 | **支持**（是取舍而非"更好"） |
| H3：门控 + L2 提高完整模型 | A1 对 B1：+0.3 acc / −1.3 F1 | **无证据** |
| H4：Residual-SE + 双池化有效 | C1 在基础增强下更差；E2 与 D1 种子 1 持平；材质 acc 仅在"强主干 + 强增强"同时具备时提升 | **单独无效；与强增强的交互提示性成立（n=1）** |
| H5：TrivialAugment + label smoothing 有效 | C1→D1 材质 acc +6 到 +11 个点（0.673 → 0.736–0.780）；bin 层面种子波动之内；E1 与 D1 种子 2 相同 | **材质层面支持；bin 层面不能确定；label smoothing 的单独作用无证据** |
| H6：规则头优于同配方 Plain | D1−D2：+4.1 / −1.4 / −1.4 | **未复现** |
| H7：prior-only 准确率更高 | 测试 10/10 不低于完整模型、验证 9/10；D1 三个种子都高于 SVM（种子 0、1 显著，种子 2 p=0.059） | **支持（较强，仅限准确率）** |
| H8：完整模型 = 更高 Garbage 召回，代价是 Blue 准确率 | 完整 0.36–0.52 对 prior-only 0.16–0.27 | **支持** |
| H9：改进后超过 SVM | 准确率：+3.0 / +0.8 / −0.3（只有 1 个种子显著）；宏 F1：三个都为正但多数 CI 跨 0；prior-only 准确率稳定高于 SVM | **完整模型：持平（acc）/ 略高（F1）；prior-only：acc 更高** |
| H10：瓶颈在材质识别 | 硬规则 + 理想材质 = 0.965 / 0.885；D1 材质 acc 0.78，`other` F1 0.44 | **支持（强）** |
| H11：TACO 上的准确率反映真实场景泛化 | TACO 全猜 Blue = 0.782，高于所有完整模型 | **不支持，TACO 准确率有误导性** |

---

## 11. 局限与威胁有效性

1. **测试集重复使用**：一些后续配置（E1、E2、种子补跑、prior-only）是看过测试表现后才决定做的，测试集 p 值偏乐观。
2. **种子数少**：D1、D2 各 3 个；其余配置只有 1 个。B1、A1、C1、E1、E2 没有种子重复，它们之间的差异不能认为可靠。
3. **早期实验未设种子**：A0、P0、B/A/C 系列和 D1/D2 种子 0 是未设种子的单次运行，不可严格复现；训练脚本后来才加入 `--seed`。
4. **GPU AMP 与 CPU fp32 的评估差异**：最多 1 张图，对结论没有影响，但数值可能有末位差异。
5. **SVM 的比较口径**：SVM 在 train+val 上重训，CNN 只用 train，对 CNN 略不利；SVM 的 C / gamma 来自验证集小网格搜索。
6. **Garbage 样本少（44）**：Garbage 召回、F1、宏 F1 噪声很大；例如 Garbage 召回 20/44 的 Wilson 95% 区间为 [0.32, 0.60]。
7. **来源与类别混淆**：Green ≈ Kaggle、Blue ≈ TrashNet，模型可能学到风格而不是材质；分来源准确率的信息量因此有限。
8. **E1 用时异常**：E1 耗时 64.3 分钟，显著长于同类运行（约 12–19 分钟）；运行中日志有一段停滞，原因不明（可能是电脑休眠或暂停）。结果文件本身正常（40 轮完整），未发现对数值的影响。
9. **内部测试集不等于真实使用场景**：手机 held-out 集尚未采集。

---

## 12. 对 Final 报告的建议

**可以写**

- 第一次 Final 低于 SVM，诊断后发现是 `inv` 类别权重过激，改为 `sqrt` 后准确率从 0.770 升到 0.852（B1）。
- 改进后的完整模型（D1）与 SVM 准确率相当（三个种子均值 0.871 对 0.859），宏 F1 略高（0.737 对 0.687），主要来自 Garbage 召回（约 0.45 对 0.25）。
- 若关掉修正项，仅用材质→规则先验，准确率可达 0.89–0.91，稳定高于 SVM，但 Garbage 召回降到约 0.22；完整模型与 prior-only 是同一取舍曲线上的两个工作点。
- 硬规则在理想材质下上限为 0.965 / 0.885，说明当前瓶颈是材质识别，尤其是 `other`（F1 0.44）和 metal（F1 0.66）。
- 在这个数据规模下，规则头相对同配方 Plain 模型没有可检测的优势；它的价值是可解释性和可诊断性（能直接读出"材质→bin"概率与规则矩阵）。
- 预训练 ResNet-18 仍是最强（0.905 / 0.811）；内部测试集上的结论以手机 held-out 集为准。

**不要写**

- "分层模型显著超过 SVM"（只有种子 0 显著）。
- "规则头有效 / 带来 X 个点提升"（未复现）。
- "label smoothing / Residual-SE / 双池化 / 门控分别带来 X 个点"（落在种子波动之内）。
- 把 prior-only 当作预先设定的主模型。
- 用 TACO 或 TrashNet 的分来源准确率作为泛化证据（全猜 Blue 已经很高）。

---

## 13. 复现与文件索引

```text
# 训练（本机 GPU，轻量化）
python scripts/run_ablation.py --power-limit 25 --epochs 40 --cooldown 45
python scripts/train_final.py --model hierarchical --tag D1_hier_v2 --out-dir results/ablation --weights sqrt --res --se --pool avgmax --gate --corr-l2 0.05 --aug trivial --label-smoothing 0.05 --seed 0

# 统计与诊断（CPU）
python scripts/paired_compare.py          # SVM、ResNet、A0、D1、D2 的配对检验
python scripts/seed_compare.py            # 多种子汇总 + 缺口消融
python scripts/prior_only_analysis.py     # prior-only 分析
python scripts/build_results_report.py    # 重新生成本文档的表格
```

| 内容 | 位置 |
|---|---|
| 各实验 summary / 曲线 / 历史 / 定性图 | `results/ablation/`、`results/final/` |
| 汇总表与柱状图 | `results/ablation/ablation_table.md`、`ablation_bar.png` |
| 配对检验 | `results/compare/paired_test.json`、`.csv` |
| 多种子汇总 | `results/compare/seed_compare.json` |
| prior-only 分析 | `results/compare/prior_only.json` |
| 逐样本测试预测 | `results/compare/test_predictions.npz`、`prior_only_predictions.npz` |
| 结果索引 | `results/README.md` |
"""


def main():
    d_split, d_src, d_testsrc, d_mat = t_data()
    text = TEMPLATE
    repl = {
        "@@T_DATA@@": d_split, "@@T_DATA_SRC@@": d_src, "@@T_DATA_TESTSRC@@": d_testsrc, "@@T_DATA_MAT@@": d_mat,
        "@@T_MASTER@@": t_master(), "@@T_PERCLASS@@": t_perclass(), "@@T_CONF@@": t_confusions(),
        "@@T_SEEDS@@": t_seeds(), "@@T_PAIRS_MAIN@@": t_pairs_main(), "@@T_PAIRS_SEED@@": t_pairs_seed(),
        "@@T_PRIOR@@": t_prior(), "@@T_PRIOR_PAIRS@@": t_prior_pairs(), "@@T_SOURCE@@": t_source(),
    }
    for k, v in repl.items():
        assert k in text, k
        text = text.replace(k, v)
    assert "@@" not in text
    OUT.write_text(text, encoding="utf-8")
    print("wrote", OUT, len(text), "chars")


if __name__ == "__main__":
    main()
