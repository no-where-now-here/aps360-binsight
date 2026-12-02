# BinSight (APS360)

Deep learning project that predicts a Toronto household waste item’s **bin** (Blue / Green / Garbage) and **material** from one photo. Low-confidence predictions abstain with “check Waste Wizard”.

## What is new in this repo (responding to proposal feedback)

- **Primary model:** a from-scratch hierarchical CNN. A material head produces a soft prior through a learnable material→bin rule matrix; a correction head adds residual logits for municipal exceptions (e.g. soiled tissues).
- **Strong DL baseline:** ImageNet-pretrained ResNet-18 with two heads (no longer treated as the main contribution).
- **Classical baseline:** HOG + HSV colour histogram + PCA + RBF-SVM.
- **Data work:** TrashNet + TACO crops + cleaned Kaggle organics, remapped with `data/label_map.csv`, pHash de-duplication, grouped 70/15/15 split.
- **Final-stage improvements (see `03_final_report/`):** smoothed class weights, gated + L2-regularised residual correction, Residual-SE backbone with avg+max pooling, TrivialAugment, and a one-factor-at-a-time ablation ladder.

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/clean_data.py
python scripts/train_baseline_svm.py
python scripts/train_models.py --model hierarchical --epochs 10     # Progress-stage model
python scripts/train_models.py --model resnet18 --epochs 8

# Final stage (GPU recommended; low-load settings are the default)
python scripts/train_final.py --all --epochs 40                      # hierarchical + plain, original recipe
python scripts/run_ablation.py --power-limit 25                      # improved recipe + ablation ladder
python scripts/predict_demo.py --ckpt results/ablation/D1_hier_v2_best.pt
python scripts/eval_phone_heldout.py --ckpt results/ablation/D1_hier_v2_best.pt
```

Processed images and raw downloads are **not** committed. See `data/processed/report.md` after cleaning for counts.
Google Colab alternative: `notebooks/train_final_colab.ipynb`.

## Layout

```
00_course_materials/   handouts, template.tex, aps360.sty, overall project guide
01_proposal/           proposal.tex/pdf, TA feedback notes, reference check, rubric
02_progress/           progress.tex/pdf, walkthrough notes, rubric
03_final_report/       final.tex, analysis / ablation notes, rubric, phone-photo plan
data/label_map.csv     municipal remapping (data/processed and data/raw are not committed)
data/phone_heldout/    locked-away phone photos for the final evaluation (README inside)
scripts/               data cleaning, baselines, training, ablation, evaluation
src/dataset.py         dataset, augmentations, class-weight schemes
src/models.py          hierarchical / plain / ResNet-18 models
notebooks/             Colab notebook
results/               metrics and figures (results/final, results/ablation, results/logs)
```

## Author

Haoyue Feng · 1013983076 · haoyue.feng@mail.utoronto.ca
