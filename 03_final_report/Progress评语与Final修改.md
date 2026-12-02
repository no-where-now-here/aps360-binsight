# Progress 评语解读 + Final 解决方案与执行方案

> Progress：**18/20（4.5/5）**。已交 Progress 不改。  
> Final：**60 分，正文 ≤ 4 页**（超 5 页得 0）。评语点名的缺口，下面都给出可执行方案。

---

## 〇、本机 GPU 检测结果（已解决调用）

| 项目 | 结果 |
|---|---|
| 显卡 | **NVIDIA GeForce RTX 5050 Laptop GPU**（约 8GB） |
| 另有核显 | Intel Arc 140T（训练请用 NVIDIA） |
| 驱动 / CUDA | Driver 597.13，nvidia-smi 显示 CUDA 13.2 |
| 原先问题 | 装的是 `torch 2.14.0+cpu`，所以 `cuda_available=False` |
| 已做修复 | 强制重装 `torch 2.11.0+cu128` + 匹配的 torchvision |
| 验证 | `torch.cuda.is_available() == True`，张量可放到 `cuda:0` |

**以后在本机训练请用：**

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
python scripts/train_final.py --all --epochs 40
```

备选：Google Colab 免费 T4/L4（若本机驱动出问题再切换）。Final 正文里写：

> Training was performed on a local NVIDIA GeForce RTX 5050 Laptop GPU (8 GB) with PyTorch CUDA 12.8.

---

## 一、评语四项 → 具体改法

### 1) Figure 1 要有真实照片 + 预测（Description −0.5）

**方案：**
- 用 `scripts/predict_demo.py` 从清洗后的 test 集抽一张真图，跑最优 hierarchical 模型；
- 输出 `results/final/demo_input_output.png`（左图右预测）；
- Final 的 Illustration 用这张图，或把该图嵌进架构总览。

**你需要做的：** 训练结束后跑一次 demo；若想更“厨房真实感”，等手机照片集好后，再换成自拍样例重跑。

### 2) 新数据 / 手机照片 held-out（Data −0.5 + Final 的 “Evaluate on new data” 10 分）

**目标数量（写进报告）：**

| 材质 | 最少张数 | 备注 |
|---|---:|---|
| cardboard / paper / plastic / metal / glass / organic / other | 各 ≥ 30 | other 可含烟头、脏纸等 |
| **合计** | **≥ 210** | 报告写 “I collected N=210+ phone photos” |

**目录约定（锁死，绝不进 train）：**

```
data/phone_heldout/
  blue_or_by_material/
    cardboard/  paper/  plastic/  metal/  glass/  organic/  other/
  README.md   # 写清：拍摄日期、未参与训练/调参
```

也可按 bin 分子文件夹，但每张必须有 (material, bin) 标签。

**拍摄注意：** 家里真实背景、不同光照；纸巾/脏纸盒等“规则例外”多拍几张；去掉含住址的信件；导出时清 EXIF。

**评估：** 训练与调参全部结束后，用最终模型在 `phone_heldout` 上算 bin acc / macro-F1，并和 merged test 对比。

### 3) 提高主模型成功率 / material accuracy（Primary −0.5）

Progress 时分层 CNN 只有 **5 个 CPU epoch** → bin 0.682、mat 0.462，低于 SVM 0.859。  
Final 在 **RTX 5050** 上按下面策略抬成绩：

| 策略 | 做法 | 为什么 |
|---|---|---|
| 加长训练 | 40 epoch + early stopping（patience 10） | 之前明显欠训 |
| Material warmup | 前 5 epoch 把 \(\lambda\) 提到 1.5 | 先把材质学好，规则先验才有用 |
| 提高 \(\lambda\) | 默认 0.75（Progress 是 0.5） | 加强 material 监督 |
| AdamW + weight decay | `1e-4` | 减轻过拟合 |
| 梯度裁剪 | max-norm 5 | 稳定训练 |
| 更大 batch | 64（GPU 显存够） | 更稳的 BN / 梯度 |
| 类别权重 | 继续用 inverse-frequency CE | Blue 太多 |
| 同预算消融 | plain CNN 用完全相同超参 | 公平证明规则头 |

**脚本：**

```bash
python scripts/train_final.py --model hierarchical --epochs 40 --warmup-material 5 --lam 0.75
python scripts/train_final.py --model plain --epochs 40 --warmup-material 5 --lam 0.75
# 或一次跑完消融：
python scripts/train_final.py --all --epochs 40
```

若 hierarchical 仍略低于 SVM：在 Discussion 诚实写差距，并强调消融里 hierarchical vs plain 的相对提升 + 自拍集表现；难度分看重的是合理设计与诚实分析，不是必须碾压所有基线。

### 4) 详细消融实验（Primary −0.5，助教点名）

**对照设计（同一 trunk）：**

| 名称 | 结构 | 作用 |
|---|---|---|
| **hierarchical**（主模型） | ConvBackbone + material head + **rule matrix** + correction | 完整设计 |
| **plain**（消融） | **同一个** ConvBackbone + material head + **直接 bin Linear** | 去掉规则路径 |
| SVM | HOG+HSV+PCA+RBF | 经典基线 |
| ResNet-18 | 预训练微调 | 强深度基线 |

**保持不变：** 数据划分、增强、优化器、epoch、batch、\(\lambda\)、warmup、早停。只改“有没有 rule matrix 分层路径”。

**Final 表最少这些列：**

`model | #params | test bin acc | macro-F1 | material acc | phone-heldout bin acc`

助教原话：*report that ablation next to the SVM after full training.*

---

## 二、Final 报告结构（60 分，正文 ≤ 4 页）

| 章节 | 分值 | 对应评语动作 |
|---|---:|---|
| Introduction | 2 | 动机 + 目标；可提规则例外 |
| Illustration | 2 | **真图 + 预测 bin** |
| Background | 2 | ≥5 相关工作 |
| Data Processing | 4 | 合并数据 + **N 张手机 held-out** |
| Architecture | 4 | hierarchical 细节 + 与 plain 消融差异 |
| Baseline | 4 | SVM（+ 可提 ResNet） |
| Quantitative | 4 | 全表 + 消融 |
| Qualitative | 4 | 对错样例；规则例外 |
| **Evaluate on new data** | **10** | **手机测试集是高分关键** |
| Discussion | 8 | GPU 训练、material、消融是否有用、confound |
| Ethics | 2 | 同 Proposal |
| Difficulty/Quality | 6 | 自设结构 + 消融 + 真实测试 |
| Writing | 8 | LaTeX 模板、简洁 |

---

## 三、本周可执行清单

1. [x] 检测并启用本机 RTX 5050（CUDA PyTorch）
2. [x] 加入 `PlainBinCNN` 消融模型
3. [x] 写 `scripts/train_final.py` / `predict_demo.py`
4. [ ] `python scripts/train_final.py --all --epochs 40`（GPU 全量 + 消融）
5. [ ] `python scripts/predict_demo.py` 生成 Figure 1 真图
6. [ ] 你拍摄 ≥210 张手机图 → `data/phone_heldout/`
7. [ ] 写评估脚本跑 phone held-out
8. [ ] 撰写 `03_final_report/final.tex`（4 页内）

---

## 四、命令速查

```bash
# 确认 GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Final 训练 + 消融（本机 RTX 5050）
python scripts/train_final.py --all --epochs 40 --batch-size 64 --lam 0.75 --warmup-material 5

# 生成报告用 demo 图
python scripts/predict_demo.py --ckpt results/final/hierarchical_best.pt
```

手机照片目录说明见：`data/phone_heldout/README.md`。
