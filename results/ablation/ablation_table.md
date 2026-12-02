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
