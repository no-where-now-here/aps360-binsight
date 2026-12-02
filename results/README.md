# 结果索引

所有数字均为测试集（660 张，`data/` 中按 split 划分的内部测试集）上的结果。bin 指 Blue / Green / Garbage 三分类；宏 F1 为三类平均。验证集仅用于选择 checkpoint，测试集不参与选择。

## 1. 三批结果分别是什么

| 目录 / 文件 | 时期 | 内容 |
|---|---|---|
| `results/` 根目录（`svm_*`、`resnet18_*`、`hierarchical_*`、`data_*`、`model_comparison.png`、`per_source_accuracy.png` 等） | 期中（Progress） | 期中报告用的模型与图。`hierarchical_best.pt` 是期中的分层 CNN（测试 0.682）。`progress.tex` 直接引用这些路径，**请勿随意移动**。 |
| `results/final/` | 第一次 Final 训练 | 分层 CNN（`inv` 权重、基础增强、无约束残差）与 Plain CNN 各一次，附带 `demo_input_output.png`。 |
| `results/ablation/` | Final 改进 + 消融 | 6 组消融（B1、A1、C1、D1、D2、B2），每组单种子，有 summary、history、曲线、定性图；汇总表为 `ablation_table.md/.csv` 和 `ablation_bar.png`。 |
| `results/logs/` | 期中 | 期中训练与评估的原始日志。 |

## 2. 主要结果汇总

| 模型 | Bin acc | 宏 F1 | Material acc | TACO | TrashNet | Kaggle | 来源 |
|---|---:|---:|---:|---:|---:|---:|---|
| 期中分层 CNN | 0.682 | 0.557 | 0.462 | 0.323 | 0.698 | 0.920 | `results/hierarchical_summary.json` |
| HOG+HSV+SVM | 0.859 | 0.687 | — | 0.556 | 0.957 | 0.864 | `results/svm_summary.json` |
| ResNet-18（预训练） | 0.905 | 0.811 | 0.835 | 0.718 | 0.944 | 0.957 | `results/resnet18_summary.json` |
| 第一次 Final 分层 CNN（A0） | 0.770 | 0.672 | 0.683 | 0.331 | 0.869 | 0.877 | `results/final/hierarchical_summary.json` |
| 第一次 Final Plain CNN（P0） | 0.736 | 0.652 | 0.653 | 0.282 | 0.810 | 0.914 | `results/final/plain_summary.json` |
| B2 不加权 | 0.876 | 0.622 | 0.706 | 0.661 | 0.941 | 0.889 | `results/ablation/B2_hier_noweight_summary.json` |
| B1 `sqrt` 权重 | 0.852 | 0.714 | 0.715 | 0.589 | 0.936 | 0.858 | `results/ablation/B1_hier_sqrt_summary.json` |
| A1 门控 + L2 | 0.855 | 0.701 | 0.709 | 0.556 | 0.941 | 0.883 | `results/ablation/A1_hier_sqrt_gate_summary.json` |
| C1 Residual-SE + avg/max | 0.850 | 0.668 | 0.673 | 0.653 | 0.912 | 0.858 | `results/ablation/C1_hier_resse_summary.json` |
| **D1 v2（推荐）** | **0.889** | **0.759** | **0.780** | 0.613 | 0.957 | 0.944 | `results/ablation/D1_hier_v2_summary.json` |
| D2 Plain，同 v2 配方 | 0.850 | 0.715 | 0.780 | 0.435 | 0.957 | 0.920 | `results/ablation/D2_plain_v2_summary.json` |

D1 的 prior-only（关闭残差）测试 acc 为 0.912、F1 为 0.736。D1 的混淆矩阵（行真实、列预测，顺序 Blue / Green / Garbage）为 `[[412,12,27],[10,155,0],[16,8,20]]`。

完整的逐项记录、统计检验与解读见 `03_final_report/实验结果完整记录与分析.md`（由 `scripts/build_results_report.py` 生成）。

## 3. 注意事项

- **单种子、660 张测试集**：accuracy 标准误约 1.2 个百分点，1 个点以内的差异不能当作结论。
- **对比口径**：SVM 用 train+val 重训，CNN 只用 train。
- **主模型选择依据是验证集**：D1 的验证集 acc（0.903）与 F1（0.779）在所有配置中最高，不是按测试集挑的。
- **测试集 68% 是 Blue**，因此同时看宏 F1 和分 source 准确率。
- **真正的泛化检验是手机 held-out 集**（`data/phone_heldout/`），目前尚未采集，结果待补。

## 4. 复现命令

```bash
# 汇总消融表（不重新训练）
python scripts/run_ablation.py --summarize-only

# 对手机 held-out 集评估推荐模型（数据就位后）
python scripts/eval_phone_heldout.py --ckpt results/ablation/D1_hier_v2_best.pt

# 重新生成 Figure 1 演示图
python scripts/predict_demo.py --ckpt results/ablation/D1_hier_v2_best.pt
```
