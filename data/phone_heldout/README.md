# Phone held-out test set（最终评估专用）

这些照片**不能**进入 train / val，也**不能**用来调超参数。  
只在所有模型训练与选模结束后，评估一次。

## 目标数量

至少 **210** 张，建议每个材质 ≥ 30：

- cardboard, paper, plastic, metal, glass, organic, other

每张需要两个标签：`material` + `bin`（blue / green / garbage）。

## 推荐目录

```
phone_heldout/
  cardboard/
  paper/
  plastic/
  metal/
  glass/
  organic/
  other/
```

在 `labels.csv` 里写：

```csv
path,material,bin
cardboard/img001.jpg,cardboard,blue
paper/tissue001.jpg,paper,green
...
```

## 拍摄建议

- 家里真实背景与多种光照
- 纸巾、脏纸盒等“材质≠桶”的例外多拍
- 一张一个主物体
- 去掉含住址的邮件；导出时尽量去掉 EXIF

## 报告里怎么写

> I collected N phone photos of household waste under varied home lighting.
> This set was locked aside and never used for training or hyperparameter tuning.
> Final numbers on this held-out set are reported in Table X.
