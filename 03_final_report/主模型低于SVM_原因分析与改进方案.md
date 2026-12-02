# 主模型为什么低于 SVM？原因、文献依据、改进方案与消融设计

> 对应代码：`src/models.py`、`src/dataset.py`、`scripts/train_final.py`、`scripts/run_ablation.py`
> 对应结果：`results/final/`（第一次 Final 训练）、`results/ablation/`（改进 + 消融）
> 写作口径：本文件所有数字都来自你本机训练出的 checkpoint 和 `results/*.json`，不是估算。

---

## 0. 一页结论

第一次 Final 训练（RTX 5050，40 epoch）得到：

| 模型 | 测试 bin acc | 宏 F1 | material acc |
|---|---:|---:|---:|
| HOG+HSV+SVM | **0.859** | 0.687 | — |
| Hierarchical CNN（第一次 Final，`inv` 权重 + 无约束残差） | 0.770 | 0.672 | 0.683 |
| Plain CNN（同主干、无规则头，消融） | 0.736 | 0.652 | 0.653 |
| ResNet-18（ImageNet 预训练） | 0.905 | 0.811 | 0.835 |

主模型低于 SVM，主要不是“分层思路不行”，而是下面四件事叠加：

1. **损失权重太激进（`1/n`，Garbage:Blue ≈ 9.3:1）+ 残差修正头没有约束**，把原本不错的“材质→规则先验”拖坏了；
2. **从零训练的浅层 CNN 在 3 千张图上缺乏归纳偏置**，金属、玻璃这类反光/透明材质学得差；
3. **对比口径不完全对等**：SVM 最终用 train+val 重训，CNN 只用 train；而且总体 accuracy 被 Blue 占 68% 的测试集抬高；
4. **数据本身很难**：TACO 是室外杂乱场景，Green 几乎全来自 Kaggle 网页图（source confound）。

最关键的诊断证据（对已训练好的 checkpoint 直接测）：**把残差修正关掉，只用“材质预测 × 规则矩阵”，测试 accuracy 就是 0.873，TACO 子集 0.766**——高于第一次 Final 的完整模型（0.770 / 0.331），也高于 SVM 的 TACO 成绩（0.556）。

---

## 1. 实测诊断（从已训练模型里测出来的证据）

### 1.1 完整模型 vs “只用规则先验”（`alpha` = 残差缩放）

对 `results/final/hierarchical_best.pt`，把推理改成 `bin_logits = log(prior) + alpha × correction`：

| alpha | 验证 acc | 验证 F1 | 测试 acc | 测试 F1 | 测试 Blue 召回 | 测试 Garbage 召回 |
|---:|---:|---:|---:|---:|---:|---:|
| 0（仅规则先验） | 0.869 | 0.715 | **0.873** | 0.679 | 0.967 | 0.182 |
| 0.1 | **0.875** | 0.727 | 0.873 | **0.700** | 0.951 | 0.250 |
| 0.2 | 0.872 | 0.726 | 0.871 | 0.704 | 0.942 | 0.273 |
| 0.5 | 0.856 | **0.736** | 0.836 | 0.687 | 0.876 | 0.364 |
| 1.0（训练时的原始设置） | 0.773 | 0.689 | 0.770 | 0.672 | 0.747 | 0.636 |

怎么读：

- 残差越大，Garbage 召回越高（0.18 → 0.64），但 Blue 被大量误判成 Garbage，总体 accuracy 从 0.873 掉到 0.770。
- **诚实说明**：验证集上 accuracy 最优是 `alpha=0.1`，F1 最优是 `alpha=0.5`，两个标准选出的 `alpha` 不一样。所以“`alpha≈0.1–0.2` 就能同时超过 SVM（0.859 / 0.687）”只是**事后诊断**，不能直接当最终成绩。正确做法是在**训练阶段**就约束残差（见第 3 节），并用消融证明。

### 1.2 按数据来源（source）的测试准确率

| 模型 | Kaggle（Green 为主） | TrashNet（studio） | TACO（室外杂乱） |
|---|---:|---:|---:|
| SVM | 0.864 | **0.957** | 0.556 |
| Plain CNN | 0.914 | 0.810 | 0.282 |
| Hierarchical（完整，`alpha=1`） | 0.877 | 0.869 | 0.331 |
| Hierarchical（仅先验，`alpha=0`） | 0.815 | 0.933 | **0.766** |
| ResNet-18 | **0.957** | 0.944 | 0.718 |

规则先验让 TACO 从 0.331 提到 0.766：说明“先预测材质、再查规则”在杂乱背景下比直接预测桶更稳；真正出问题的是后面那一步无约束残差。

### 1.3 混淆矩阵：错误主要是 Blue → Garbage

| 模型 | Blue→Garbage 错误数（共 451 个 Blue） | Garbage 精确率 |
|---|---:|---:|
| Hierarchical（完整） | **102** | 0.196 |
| Plain | **121** | 0.189 |
| SVM | 12 | 0.440 |

残差修正向量的平均值（对应 `[blue, green, garbage]` 三个 logit 的加量）：

| 真实类别 | 平均修正量 |
|---|---|
| Blue | `[+0.575, −1.302, +0.445]` |
| Green | `[−0.765, +1.061, −0.331]` |
| Garbage | `[−0.229, −1.149, +1.228]` |

也就是说：对 Blue 图片，修正量把 Garbage 的 logit 也抬高了 +0.445，**把规则先验本来拉开的 Blue–Garbage 间隔缩小了**；材质稍有不确定（比如褶皱塑料）就会翻成 Garbage。

### 1.4 材质头本身也不够强

主模型材质 accuracy 只有 0.683：

| 材质 | F1 |
|---|---:|
| organic | 0.889 |
| cardboard | 0.825 |
| paper | 0.718 |
| plastic | 0.629 |
| glass | 0.612 |
| **metal** | **0.397**（召回仅 0.305） |
| **other** | **0.364** |

规则矩阵（学出来的）本身很合理：cardboard/plastic/metal/glass → 约 0.92–0.94 Blue；organic → 0.93 Green；other → 0.95 Garbage；paper → 0.69 Blue + 0.22 Green（对应“用过的纸巾进 Green”）。所以**规则那一半是对的，瓶颈在“材质识别”和“残差失控”**。

---

## 2. 原因分析（逐条 + 文献依据）

### 原因 1：`1/n` 损失权重过于激进，加上无约束的残差头

**代码事实**：`class_weights("bin")` 用纯逆频率。训练集 Blue 2108 / Green 762 / Garbage 227，权重为 `[0.23, 0.636, 2.134]`，Garbage 与 Blue 差 **9.3 倍**。

**为什么会伤害准确率**：

- Garbage 只有 227 张，权重又最大，模型最容易的“省力办法”就是用残差头给 Garbage 加偏置，去拿那 9 倍的损失权重，而不是学更好的视觉特征。
- Cui et al.（CVPR 2019）在 *Class-Balanced Loss Based on Effective Number of Samples* 里指出：直接用类别频率倒数作为权重在大规模长尾数据上表现并不好，实践中常改用“频率平方根的倒数”这类**平滑权重**；他们进一步提出用有效样本数 \((1-\beta^{n})/(1-\beta)\) 来得到更平滑的权重。
- Cao et al.（LDAM，NeurIPS 2019）观察到：在训练早期之前，重加权/重采样反而不如普通 ERM；他们建议**先用普通方式学特征，再对分类器做重平衡**（两阶段解耦，Kang et al., ICLR 2020 也得到类似结论）。
- Byrd & Lipton（ICML 2019）*What is the Effect of Importance Weighting in Deep Learning?* 发现：对于可分数据，深度网络训练足够久后，重要性权重的影响会逐渐消失，权重主要影响训练早期。
  （**更正**：我之前口头说“过激重加权会损害特征”，这个概括过头了。更准确的说法是：重加权在深度网络里效果有限且不稳定，主要作用于早期训练，所以更值得做的是**平滑权重 + 约束残差**，而不是把权重开得更大。）
- Menon et al.（ICLR 2021）*Long-tail Learning via Logit Adjustment* 提出在 logit 层面按类别先验做校正，而不是只靠改梯度权重。

**我们的对应改法**：`--weights sqrt`（Garbage:Blue ≈ 3.05:1）、`--weights cb`（有效样本数）、`--gate --corr-l2`（约束残差）。

### 原因 2：小数据 + 从零训练的浅层 CNN，归纳偏置不如 HOG+HSV

- TrashNet 原始报告（Thung & Yang, 2016）：SIFT+SVM 约 63–65%，从零训练的 CNN 只有约 22%。
- *SVMnet*（IEEE Access 2022）：训练集很小时，基于 SVM 的方法比从零训练的 ResNet 精度更高；只有训练集变大或使用预训练时，CNN 才反超。
- 同类对比里（如 Oxford-Pet 小数据消融）：从零训练的紧凑残差 CNN 约 50%，ImageNet 预训练 ResNet-18 约 90%，**数据增强是从零训练里提升最大的单项**。
- 我们的主干只有 4 个普通卷积块 + 全局平均池化，没有残差、没有通道注意力；金属（反光）和玻璃（透明）的 F1 最低，与此一致。
- HOG（边缘/形状）+ HSV（颜色）这两种固定特征，恰好能抓住纸箱的棕色、厨余的绿/红色、瓶罐的轮廓，所以 SVM 在 3 千张图上很难被浅层 CNN 超过。

**我们的对应改法**：`--res --se --pool avgmax`（残差 + SE 通道注意力 + 平均/最大池化）、`--aug trivial`（TrivialAugment + RandomErasing）、`--label-smoothing 0.05`。主干仍然是**自己设计、从零训练**，满足 Proposal 评语对“主模型是你自己的”的要求。

### 原因 3：对比口径与指标

- **数据量不对等**：`train_baseline_svm.py` 选完超参后把 **train+val（3759 张）** 合并重训 SVM；CNN 只用 train（3097 张），少约 17% 的数据。
- **总体 accuracy 被 Blue 抬高**：测试集 Blue 占 451/660 = 68.3%。SVM 的 Garbage 召回只有 0.25，它靠“拿不准就归 Blue”拿到 0.859；用宏 F1 看，差距很小（SVM 0.687 vs 第一次 Final 的 0.672）。
- 报告里应同时报告 **accuracy、宏 F1、Garbage 召回、按 source 的 accuracy**，并说明 SVM 用了更多训练数据。

### 原因 4：数据本身的难点

- TACO 的物体常常透明、变形、被遮挡、背景复杂（Proença & Simões 2020）；ZeroWaste（2021）也强调实验室式数据集与真实杂乱场景之间的域差距。
- Green 样本几乎全部来自 Kaggle 网页图（source confound），模型可能在学“图片风格”而不是“该扔哪个桶”。这是最终**必须用手机照片 held-out 集检验**的原因。
- 材质损失里 `other` 权重 2.74（是 organic 的 6.6 倍），而 `other` 的样本又杂，导致材质头过度把难样本归到 `other`（精确率仅 0.259），进而被规则矩阵推向 Garbage。

---

## 3. 改进方案（已经写进代码，可用命令行开关复现）

| 改进 | 做法 | 命令行开关 | 对应原因 |
|---|---|---|---|
| 平滑类别权重 | `1/√n`（Garbage:Blue ≈ 3:1）；也支持 `cb`（有效样本数）和 `none` | `--weights sqrt` | 原因 1 |
| 残差门控 | `bin_logits = log(prior) + g(h)·corr(h)`；`g=σ(Linear)`，偏置初始化为 −2（初始约 0.12），修正头最后一层零初始化 → 训练从“纯规则先验”出发 | `--gate` | 原因 1 |
| 残差 L2 正则 | 损失里加 `λ·mean(corr²)`，只有视觉证据足够强时才允许推翻先验 | `--corr-l2 0.05` | 原因 1 |
| Residual 块 | 每个卷积块加 1×1 shortcut | `--res` | 原因 2 |
| SE 通道注意力 | Hu et al., CVPR 2018；缩减比 8 | `--se` | 原因 2 |
| 平均 + 最大池化 | 全局平均池化与全局最大池化拼接，保留局部高光/边缘响应 | `--pool avgmax` | 原因 2（金属反光） |
| TrivialAugment + RandomErasing | Müller & Hutter, ICCV 2021；无需调参；随机擦除模拟 TACO 的遮挡 | `--aug trivial` | 原因 2、4 |
| Label smoothing | 0.05，减轻过拟合 | `--label-smoothing 0.05` | 原因 2 |

“改进后的主模型”（v2）的完整命令：

```bash
python scripts/train_final.py --model hierarchical --tag D1_hier_v2 --out-dir results/ablation \
  --weights sqrt --gate --corr-l2 0.05 --res --se --pool avgmax --aug trivial --label-smoothing 0.05
```

参数量：第一次 Final 的主模型 1.21M；v2 为 1.38M（仍约为 ResNet-18 的 1/8）。

**轻量化运行**（这台电脑之前出现过 `CLOCK_WATCHDOG_TIMEOUT` 蓝屏）：图片缓存进内存、`num_workers=0`、混合精度 AMP、GPU 功耗上限 25 W、逐个运行、运行前等 GPU 降温、运行间隔休息 45 秒、可断点续跑（已有结果的实验自动跳过）。

---

## 4. 消融实验设计（一次只改一件事）

`scripts/run_ablation.py` 按“阶梯”逐项叠加，每一行只比上一行多一个改动：

| ID | 与上一行相比改了什么 | 回答的问题 |
|---|---|---|
| P0 `plain_orig` | 无规则头的同主干 CNN（第一次 Final） | 规则头是否有用（对照） |
| A0 `hier_orig` | 第一次 Final 的主模型（`inv` 权重、基础增强、无约束残差） | 起点 |
| B1 `hier_sqrt` | `inv` → `sqrt` 权重 | 平滑权重对 Blue→Garbage 误判的影响 |
| A1 `hier_sqrt_gate` | + 门控残差 + L2 | 约束残差能否保住规则先验的收益 |
| C1 `hier_resse` | + Residual-SE + 平均/最大池化 | 更强主干对材质（尤其金属/玻璃）的提升 |
| D1 `hier_v2` | + TrivialAugment + label smoothing | 增强/正则对泛化（含 TACO）的提升 |
| D2 `plain_v2` | 与 D1 **完全相同的训练配方，但去掉规则头** | 在改进后的配方下，规则头是否仍然有用 |
| B2 `hier_noweight`（旁支） | 完全不加类别权重 | 权重本身是否必要 |

每个实验都会同时记录：测试 accuracy / 宏 F1 / 材质 accuracy、**prior-only（关闭残差）的 accuracy 与 F1**、按 source 的 accuracy、混淆矩阵。

为什么要有 D2：第一次 Final 里 Hierarchical 比 Plain 高约 3.4 个百分点，但那是在“不够好”的训练配方下。D2 回答的是——**换成更好的配方以后，规则头的优势还在吗？** 这是 Discussion 里最有说服力的一问。

结果表（由脚本生成 `results/ablation/ablation_table.md`，下面是跑完后的内容）：

| ID | Setting | Params | Bin acc | Macro-F1 | Mat acc | Prior-only acc | Prior-only F1 | TACO | TrashNet | Kaggle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0_plain_orig | Plain CNN (inv w, base aug) | 1.18M | 0.736 | 0.652 | 0.653 | - | - | 0.282 | 0.810 | 0.914 |
| A0_hier_orig | Hierarchical (inv w, base aug) [first Final run] | 1.21M | 0.770 | 0.672 | 0.683 | - | - | 0.331 | 0.869 | 0.877 |
| B2_hier_noweight | + no class weights (side study) | 1.21M | 0.876 | 0.622 | 0.706 | 0.876 | 0.609 | 0.661 | 0.941 | 0.889 |
| B1_hier_sqrt | + smoothed weights 1/sqrt(n) | 1.21M | 0.852 | 0.714 | 0.715 | 0.883 | 0.674 | 0.589 | 0.936 | 0.858 |
| A1_hier_sqrt_gate | + gated residual + L2 | 1.21M | 0.855 | 0.701 | 0.709 | 0.895 | 0.695 | 0.556 | 0.941 | 0.883 |
| C1_hier_resse | + Residual-SE + avg/max pool | 1.38M | 0.850 | 0.668 | 0.673 | 0.856 | 0.667 | 0.653 | 0.912 | 0.858 |
| D1_hier_v2 | + TrivialAugment + label smoothing (v2) | 1.38M | 0.889 | 0.759 | 0.780 | 0.912 | 0.736 | 0.613 | 0.957 | 0.944 |
| D2_plain_v2 | Plain CNN, same v2 recipe (control) | 1.24M | 0.850 | 0.715 | 0.780 | - | - | 0.435 | 0.957 | 0.920 |
| ref | HOG+HSV+SVM | - | 0.859 | 0.687 | - | - | - | 0.556 | 0.957 | 0.864 |
| ref | ResNet-18 (pretrained) | - | 0.905 | 0.811 | 0.835 | - | - | 0.718 | 0.944 | 0.957 |

> 测试集 660 张；每个配置只训练了 1 个随机种子，验证集 F1 选 checkpoint，测试集不参与选择。660 张下 accuracy 的标准误约 1.2 个百分点，所以 1 个点以内的差异不能当作结论。

### 4.1 实测结果解读（诚实版）

**总体：改进后的 v2（D1）测试 accuracy 0.889、宏 F1 0.759，超过 SVM（0.859 / 0.687），仍低于预训练 ResNet-18（0.905 / 0.811）。** 单看 accuracy 比 SVM 高 3.0 个点，约 2.5 个标准误；宏 F1 高 7.2 个点。但这是单种子、非配对比较，报告里应写“高于”而不是“显著高于”。

| 改动 | 现象 | 能下的结论 |
|---|---|---|
| A0 → B1（`inv` → `sqrt` 权重） | acc 0.770 → 0.852，F1 0.672 → 0.714，TACO 0.331 → 0.589 | **有效，是第一次 Final 偏低的最大单一原因**，和诊断一致 |
| B2（完全不加权） | acc 最高 0.876，但 F1 只有 0.622 | 权重是“用 accuracy 换少数类召回”的杠杆：不加权 accuracy 高、Garbage 召回差；`sqrt` 是折中 |
| B1 → A1（门控 + L2） | acc 0.852 → 0.855，F1 0.714 → 0.701；prior-only 升到 0.895 | **在单种子噪声范围内，没有明确收益**。只能说“约束残差使先验更干净”，不能说“提高了完整模型” |
| A1 → C1（Residual-SE + 双池化，仍用基础增强） | F1 0.701 → 0.668，约 24 轮早停（最优在第 14 轮） | **单独加主干没有帮助**，甚至略差；更深的主干在弱增强下更早过拟合 |
| C1 → D1（TrivialAugment + label smoothing） | acc 0.850 → 0.889，F1 0.668 → 0.759，material acc 0.673 → 0.780，Kaggle 0.858 → 0.944 | **本阶梯中收益最大的一步**。注意这一步同时改了两个东西（增强和 label smoothing），无法分开归因；也没有“基础主干 + 强增强”这一格，所以“Residual-SE 在强增强下是否有用”本次没有被单独验证 |
| D1 vs D2（同 v2 配方，有无规则头） | acc 0.889 vs 0.850，F1 0.759 vs 0.715，TACO 0.613 vs 0.435；material acc 两者都是 0.780 | **单种子下看似有用，但多种子未复现（见 4.2）。**两者材质能力一样，差距来自 bin 决策，这正是“把领域规则写进结构”的作用 |

**几个需要如实写明的细节：**

1. **残差并不总是帮忙。** 在所有配置里，prior-only（关掉残差）的 accuracy 都不低于完整模型（D1：0.912 vs 0.889），但完整模型的宏 F1 更高（0.759 vs 0.736）。也就是说残差用一点 accuracy 换回了少数类（Garbage）的召回。是否值得，取决于你更看重哪个指标；报告里应同时给出两者。
2. **Garbage 仍是短板。** D1 混淆矩阵（行真实、列预测，顺序 Blue / Green / Garbage）为 `[[412,12,27],[10,155,0],[16,8,20]]`：Garbage 召回只有 20/44 = 45%，Blue→Garbage 误判 27/451 = 6%（第一次 Final 为 102/451 = 23%，SVM 为 12/451 = 3%）。Garbage 精确率 20/(27+0+20) = 0.43，和 SVM 的 0.44 持平。
3. **TACO 仍低于 ResNet-18**：0.613 对 0.718，高于 SVM 的 0.556。TrashNet 与 SVM 持平（0.957），Kaggle 0.944 接近 ResNet-18（0.957）。
4. **与 SVM 的对比口径依旧不对等**：SVM 用 train+val 重训，CNN 只用 train。这对 CNN 不利，所以 0.889 vs 0.859 的比较偏保守。
5. 所有数字都在这 660 张内部测试集上。**真正检验泛化的是手机 held-out 集**，目前还没拍，这是 Final 里还缺的 10 分证据。

**暂定主模型配置：D1 `hier_v2`，但它相对 SVM 的优势未经多种子确认（见 4.2）**（验证集 acc 0.903 / F1 0.779 都是所有配置中最高，测试表现也最好；选择依据是验证集，不是测试集）。

### 4.2 多种子复现（修正 4.1 的结论）

补跑后 D1 与 D2 各有 3 个种子（种子 0 为原始单次运行），用 `scripts/seed_compare.py` 汇总（测试集 660 张）：

| 方案 | 准确率（均值 ± sd） | 宏 F1（均值 ± sd） |
|---|---:|---:|
| D1 分层 v2（3 种子） | 0.871 ± 0.017 | 0.737 ± 0.026 |
| D2 Plain v2（3 种子） | 0.866 ± 0.016 | 0.741 ± 0.023 |
| SVM（确定性） | 0.859 | 0.687 |
| ResNet-18（1 种子） | 0.905 | 0.812 |

- **D1 相对 SVM**：种子 0 为 +3.0 点（p=0.045），种子 1 为 +0.8 点（p=0.70），种子 2 为 −0.3 点（p=0.92）。**准确率与 SVM 基本持平**；宏 F1 三个种子都高于 SVM（+2.1 到 +7.2 点）。
- **D1 相对 D2（规则头）**：种子 0 为 +4.1 点（p=0.0007），种子 1 为 −1.4 点，种子 2 为 −1.4 点。**规则头的准确率优势没有复现**，之前 4.1 中的说法不成立。
- **缺口消融（单种子，仅供参考）**：去掉 label smoothing（E1）准确率 0.856，去掉 Residual-SE 与 avg+max 池化（E2）准确率 0.867。这两个数都落在 D1 三个种子的范围（0.856–0.889）之内，而且与之配对比较时用的是 D1 最好的种子 0，p 值（0.001 / 0.067）偏小，**不能据此认定 label smoothing 或 SE/双池化有效**。
- 完整的数据记录与分析见 `实验结果完整记录与分析.md`；其中第 6 节还给出了"关掉残差、只用规则先验"的结果（准确率更高，Garbage 召回更低）。

报告口径应改为：改进后的模型与 SVM 准确率相当、宏 F1 略高；它的收益主要来自类别权重平滑与强增强，规则头的贡献在本数据规模下不能可靠地区分。手机 held-out 集才是决定性证据。

---

## 5. 报告里怎么写（建议口径）

可以写：

- “Our first full GPU run reached 0.770 bin accuracy, below the HOG+HSV+SVM baseline (0.859). Diagnosing the trained model showed that the material→rule prior alone reaches 0.873, and that an unconstrained residual correction trained with very aggressive 1/n class weights eroded it.”
- “We therefore smoothed the class weights, gated and regularised the residual, strengthened the backbone with residual/SE blocks and avg+max pooling, and used TrivialAugment; each change is evaluated in a one-factor-at-a-time ablation.”
- “SVM was refit on train+val, whereas all neural models use train only; we report macro-F1 and per-source accuracy because the test set is 68% Blue.”
- 如果 v2 仍低于 SVM 或 ResNet-18：直接写“从零训练的 1.4M 参数模型在 3 千张图上与预训练模型有差距，这与文献一致；价值在于可解释的规则路径与消融结论”，并用手机 held-out 集的结果说话。

不要写：

- “分层模型一定比 SVM 好”（除非 v2 的结果真的支持）；
- 把 `alpha` 事后扫描得到的 0.87 当作最终测试成绩。

---

## 6. 文献清单（可加入 `references.bib`）

1. G. Thung, M. Yang. *Classification of Trash for Recyclability Status.* Stanford CS229 project report, 2016. — TrashNet；SIFT+SVM 约 63–65%，从零训练 CNN 约 22%。
2. P. F. Proença, P. Simões. *TACO: Trash Annotations in Context for Litter Detection.* arXiv:2003.06975, 2020. <https://arxiv.org/abs/2003.06975>
3. D. Bashkirova et al. *ZeroWaste Dataset: Towards Deformable Object Segmentation in Cluttered Scenes.* CVPR 2022 (arXiv:2106.02740). <https://arxiv.org/abs/2106.02740>
4. Y. Cui, M. Jia, T.-Y. Lin, Y. Song, S. Belongie. *Class-Balanced Loss Based on Effective Number of Samples.* CVPR 2019. <https://arxiv.org/abs/1901.05555>
5. K. Cao, C. Wei, A. Gaidon, N. Arechiga, T. Ma. *Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss.* NeurIPS 2019. <https://papers.nips.cc/paper_files/paper/2019/file/621461af90cadfdaf0e8d4cc25129f91-Paper.pdf>
6. J. Byrd, Z. Lipton. *What is the Effect of Importance Weighting in Deep Learning?* ICML 2019. <https://arxiv.org/abs/1812.03372>
7. A. K. Menon et al. *Long-tail Learning via Logit Adjustment.* ICLR 2021. <https://arxiv.org/abs/2007.07314>
8. B. Kang et al. *Decoupling Representation and Classifier for Long-Tailed Recognition.* ICLR 2020. <https://arxiv.org/abs/1910.09217>
9. T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017. <https://arxiv.org/abs/1708.02002>
10. J. Hu, L. Shen, G. Sun. *Squeeze-and-Excitation Networks.* CVPR 2018. <https://arxiv.org/abs/1709.01507>
11. S. G. Müller, F. Hutter. *TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation.* ICCV 2021. <https://openaccess.thecvf.com/content/ICCV2021/html/Muller_TrivialAugment_Tuning-Free_Yet_State-of-the-Art_Data_Augmentation_ICCV_2021_paper.html>
12. K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.（已在 `references.bib`）
13. SVMnet: *Non-Parametric Image Classification Based on Convolutional Ensembles of SVMs for Small Training Sets.* IEEE Access 2022. <https://doi.org/10.1109/access.2022.3154405>
14. WasteNet: *Waste Classification at the Edge for Smart Bins.* arXiv:2006.05873. <https://arxiv.org/abs/2006.05873>
15. *Automatic Image-Based Waste Classification.* (TrashNet 上 VGG / Inception / ResNet 对比，最佳 88.6%). <http://refbase.cvc.uab.es/files/RSV2019.pdf>
16. *ResSeMo: deep convolutional neural network integration for high-accuracy waste classification and efficient processing.* Scientific Reports, 2026. <https://www.nature.com/articles/s41598-026-45814-5> — ResNeXt + SE + MobileNetV3；TrashNet 91.3%，TACO 86.9%。

> 引用前请在原文里核对作者、会议和数字；其中第 3、7、8、9 条的作者/会议信息来自我对原论文的了解，建议在写 `references.bib` 时再对一次。

---

## 7. 下一步

1. ~~跑完消融~~（已完成，6 组全部在 `results/ablation/`）；
2. 用 D1 `hier_v2` 的 checkpoint（`results/ablation/D1_hier_v2_best.pt`）在 **手机 held-out 集**上评估一次（`scripts/eval_phone_heldout.py`），拍摄计划见 `data/phone_heldout/README.md`；
3. 把表格与上面的分析写进 `03_final_report/final.tex` 的 Quantitative / Discussion 部分（正文 ≤ 4 页，重点放结论，细节留在仓库里）。
