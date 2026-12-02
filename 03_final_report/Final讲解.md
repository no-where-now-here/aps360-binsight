# Final 报告讲解（怎么写、怎么对齐 60 分）

> 正文 **≤ 4 页**（模板页数；超 5 页整份 0 分）。  
> Progress 已交且 18/20，**不要改 Progress PDF**；Final 独立成文。

---

## 分值 → 你已经/将要交什么

| 项 | 分 | 材料 |
|---|---:|---|
| Intro | 2 | 多伦多分桶动机 + 规则例外 |
| Illustration | 2 | `results/final/demo_input_output.png`（真图+预测） |
| Background | 2 | ≥5 引用（`03_final_report/references.bib`） |
| Data | 4 | 合并数据 + **手机 held-out 数量与协议** |
| Architecture | 4 | hierarchical + plain 消融差异 |
| Baseline | 4 | SVM（+ ResNet 可提） |
| Quantitative | 4 | `ablation_comparison.csv` 填表 |
| Qualitative | 4 | `*_qualitative.png` + 规则例外讨论 |
| **New data** | **10** | `eval_phone_heldout.py` 一次锁死评估 |
| Discussion | 8 | GPU 训练、material warmup、消融是否有用、domain shift |
| Ethics | 2 | EXIF / 邮件隐私 / 非官方指引 |
| Difficulty | 6 | 自设结构 + 同 trunk 消融 + 手机集 |
| Writing | 8 | LaTeX、图表清晰 |

---

## 训练结束后你要跑的命令

```bash
# 1) 确认消融结果
type results\final\ablation_comparison.csv
type results\final\hierarchical_summary.json
type results\final\plain_summary.json

# 2) Figure 1
python scripts/predict_demo.py --ckpt results/final/hierarchical_best.pt

# 3) 手机集（你拍完并放进 data/phone_heldout/ 之后）
python scripts/eval_phone_heldout.py --ckpt results/final/hierarchical_best.pt

# 4) 编译 PDF
cd 03_final_report
pdflatex final.tex
bibtex final
pdflatex final.tex
pdflatex final.tex
```

把 JSON 里的数字填进 `03_final_report/final.tex` 的 TBD 表格。

---

## 手机拍照（你亲自做，10 分核心）

见 `data/phone_heldout/README.md`。最低 **210 张**，每材质 ≥30。  
拍完放文件夹或写 `labels.csv`，再跑上面的 eval。**调参时绝不能看这批分数。**

---

## Discussion 可写的诚实点

- Progress 欠训（CPU 5 epoch）→ Final 用 RTX 5050 训满 + early stop  
- Material warmup / 更高 λ 是为了让规则先验有意义  
- Ablation：hierarchical vs plain，同 backbone / 同预算  
- 若仍低于 SVM：强调相对消融提升 + 手机域偏移，不硬吹刷榜  
- Source confound：按 source 报 test acc（summary 里已有）
