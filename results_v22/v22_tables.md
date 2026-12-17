## Table A. Standard protocol (the 10 v21 folds), mean ± SD over folds

| Method | Folds | Acc | Precision | Recall | F1 | WER | Correct/tested |
|---|---|---|---|---|---|---|---|
| TCN (base strategy) | 10 | 39.2 ± 4.7 | 34.7 ± 4.8 | 40.4 ± 4.9 | 34.9 ± 4.9 | 59.8 ± 5.1 | 533/1360 |
| BiLSTM (base strategy) | 10 | 39.7 ± 3.8 | 35.0 ± 4.2 | 40.8 ± 4.2 | 35.3 ± 4.0 | 60.6 ± 5.7 | 540/1360 |
| BiGRU (base strategy) | 10 | 41.1 ± 4.4 | 35.8 ± 4.3 | 42.3 ± 4.3 | 36.3 ± 4.2 | 59.0 ± 6.0 | 559/1360 |
| Transformer (base strategy) | 10 | 42.4 ± 4.5 | 38.6 ± 5.1 | 43.6 ± 4.8 | 38.4 ± 4.8 | 56.7 ± 5.1 | 577/1360 |
| AMTF-Net v21 | 10 | 42.7 ± 3.7 | 37.6 ± 5.0 | 44.1 ± 4.0 | 38.0 ± 4.4 | 56.6 ± 4.8 | 581/1360 |
| C1 gated+face | 10 | 44.7 ± 4.0 | 39.3 ± 4.1 | 45.5 ± 4.2 | 39.3 ± 4.2 | 55.4 ± 4.4 | 608/1360 |
| C1 gated+face + TTA | 10 | 45.1 ± 4.3 | 39.2 ± 4.4 | 45.7 ± 4.3 | 39.4 ± 4.3 | 55.5 ± 4.7 | 613/1360 |
| C3 +mirror + TTA | 5 | 45.9 ± 6.8 | 39.6 ± 7.7 | 47.3 ± 6.8 | 40.3 ± 7.2 | 54.2 ± 7.7 | 312/680 |
| Ensemble of 5 (v21) | 10 | 46.1 ± 4.9 | 43.0 ± 6.1 | 47.6 ± 5.1 | 42.4 ± 5.6 | 52.6 ± 5.6 | 627/1360 |
| Transformer+aug | 10 | 46.2 ± 2.4 | 40.8 ± 3.6 | 47.1 ± 3.2 | 40.9 ± 3.3 | 54.3 ± 4.0 | 628/1360 |
| C3 +mirror | 5 | 46.6 ± 6.1 | 39.9 ± 6.8 | 47.7 ± 5.9 | 40.8 ± 6.2 | 53.5 ± 7.3 | 317/680 |
| C2 mean+face | 10 | 47.1 ± 3.4 | 41.5 ± 2.8 | 48.1 ± 3.0 | 41.8 ± 2.9 | 53.1 ± 4.1 | 641/1360 |
| Transformer+aug + TTA | 10 | 47.2 ± 2.8 | 42.1 ± 4.6 | 48.4 ± 4.1 | 42.2 ± 4.3 | 53.1 ± 4.4 | 642/1360 |
| C2 mean+face + TTA | 10 | 48.3 ± 4.1 | 42.5 ± 4.2 | 49.3 ± 3.7 | 42.9 ± 3.9 | 51.5 ± 4.3 | 657/1360 |
| C3 -handdrop | 5 | 48.5 ± 2.9 | 43.0 ± 3.6 | 48.7 ± 3.3 | 43.3 ± 3.3 | 50.9 ± 4.9 | 330/680 |
| BiLSTM+aug + TTA | 10 | 48.8 ± 4.9 | 43.0 ± 5.0 | 49.7 ± 5.0 | 43.3 ± 4.9 | 51.3 ± 5.0 | 663/1360 |
| BiLSTM+aug | 10 | 49.3 ± 4.6 | 44.0 ± 5.2 | 50.4 ± 4.9 | 44.2 ± 4.8 | 51.2 ± 4.4 | 671/1360 |
| C3 -masked resampling | 5 | 49.7 ± 6.9 | 44.5 ± 7.5 | 50.0 ± 7.0 | 44.4 ± 7.0 | 49.3 ± 7.3 | 338/680 |
| C3 -handdrop + TTA | 5 | 49.7 ± 3.1 | 44.4 ± 3.9 | 49.9 ± 3.6 | 44.2 ± 3.7 | 49.9 ± 4.0 | 338/680 |
| C3 mean+noface | 10 | 50.2 ± 4.4 | 45.3 ± 4.9 | 51.4 ± 4.2 | 45.1 ± 4.5 | 49.4 ± 4.3 | 683/1360 |
| BiGRU+aug + TTA | 10 | 50.5 ± 3.3 | 44.8 ± 4.7 | 51.6 ± 3.7 | 45.0 ± 4.0 | 49.4 ± 3.5 | 687/1360 |
| BiGRU+aug | 10 | 50.7 ± 3.5 | 45.7 ± 4.4 | 51.6 ± 3.7 | 45.5 ± 3.8 | 49.1 ± 3.8 | 689/1360 |
| C3 mean+noface + TTA | 10 | 50.9 ± 4.1 | 46.5 ± 4.3 | 52.2 ± 3.9 | 46.0 ± 4.0 | 48.7 ± 4.0 | 692/1360 |
| C3 -affine | 5 | 51.2 ± 5.3 | 46.4 ± 6.5 | 51.6 ± 5.1 | 46.3 ± 5.9 | 48.2 ± 6.3 | 348/680 |
| C3 -affine + TTA | 5 | 51.6 ± 5.3 | 47.4 ± 5.2 | 52.0 ± 5.1 | 46.9 ± 5.1 | 48.2 ± 5.7 | 351/680 |
| C3 -masked resampling + TTA | 5 | 51.8 ± 5.9 | 46.2 ± 5.9 | 52.7 ± 5.8 | 46.3 ± 5.7 | 47.9 ± 6.6 | 352/680 |
| TCN+aug + TTA | 10 | 52.0 ± 4.8 | 46.6 ± 4.6 | 52.8 ± 5.3 | 46.6 ± 4.9 | 48.1 ± 5.1 | 707/1360 |
| TCN+aug | 10 | 52.1 ± 4.8 | 47.0 ± 5.0 | 52.8 ± 5.6 | 46.7 ± 5.4 | 48.0 ± 5.2 | 709/1360 |
| Nested selection | 5 | 52.5 ± 8.6 | 47.2 ± 8.5 | 52.9 ± 8.8 | 47.2 ± 8.6 | 46.3 ± 10.3 | 357/680 |
| C4 mean+noface+part | 10 | 52.6 ± 5.8 | 48.0 ± 5.7 | 53.6 ± 5.9 | 47.9 ± 5.7 | 46.5 ± 7.1 | 716/1360 |
| C4 mean+noface+part + TTA | 10 | 52.7 ± 4.9 | 47.8 ± 4.8 | 53.3 ± 4.9 | 47.6 ± 4.7 | 46.8 ± 6.3 | 717/1360 |
| Nested selection + TTA | 5 | 52.8 ± 8.0 | 46.7 ± 7.3 | 53.3 ± 7.5 | 47.2 ± 7.4 | 46.2 ± 9.5 | 359/680 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) | 10 | 55.8 ± 4.3 | 50.1 ± 5.1 | 56.5 ± 3.6 | 50.3 ± 4.6 | 43.4 ± 5.1 | 759/1360 |
| Heterogeneous ensemble (C1-C4 + 4 baselines, new training strategy, TTA) | 10 | 56.9 ± 4.3 | 51.3 ± 4.6 | 57.8 ± 3.8 | 51.3 ± 4.2 | 42.6 ± 5.0 | 774/1360 |

## Table B. Paired tests: AMTF-Net++ (ensemble of C1-C4 + TTA) vs each method

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs AMTF-Net v21 | 10 | +13.09 ± 3.98 | 10/0 | 0.002 | < 0.001 | 244/66 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs Transformer (base strategy) | 10 | +13.38 ± 3.76 | 10/0 | 0.002 | < 0.001 | 254/72 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs BiLSTM (base strategy) | 10 | +16.10 ± 3.47 | 10/0 | 0.002 | < 0.001 | 287/68 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs BiGRU (base strategy) | 10 | +14.71 ± 2.27 | 10/0 | 0.002 | < 0.001 | 267/67 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs TCN (base strategy) | 10 | +16.62 ± 4.54 | 10/0 | 0.002 | < 0.001 | 295/69 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs Ensemble of 5 (v21) | 10 | +9.71 ± 3.39 | 10/0 | 0.002 | < 0.001 | 203/71 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs Nested selection + TTA | 5 | +3.09 ± 3.80 | 3/1 | 0.250 | 0.292 | 53/32 0.029 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs Nested selection | 5 | +3.38 ± 4.81 | 4/1 | 0.250 | 0.354 | 57/34 0.021 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs C1 gated+face | 10 | +11.10 ± 5.34 | 10/0 | 0.002 | 0.007 | 190/39 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs C2 mean+face | 10 | +8.68 ± 2.90 | 10/0 | 0.002 | < 0.001 | 157/39 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs C3 mean+noface | 10 | +5.59 ± 3.22 | 9/0 | 0.004 | 0.017 | 124/48 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs C4 mean+noface+part | 10 | +3.16 ± 4.00 | 8/1 | 0.020 | 0.214 | 112/69 0.002 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs Transformer+aug + TTA | 10 | +8.60 ± 3.94 | 10/0 | 0.002 | 0.005 | 196/79 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs BiGRU+aug + TTA | 10 | +5.29 ± 4.45 | 9/1 | 0.004 | 0.075 | 170/98 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs BiLSTM+aug + TTA | 10 | +7.06 ± 5.54 | 10/0 | 0.002 | 0.060 | 191/95 < 0.001 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs TCN+aug + TTA | 10 | +3.82 ± 3.48 | 9/1 | 0.014 | 0.096 | 169/117 0.003 |
| AMTF-Net++ (ensemble of C1-C4 + TTA) vs Heterogeneous ensemble (C1-C4 + 4 baselines, new training strategy, TTA) | 10 | -1.10 ± 2.20 | 2/7 | 0.188 | 0.419 | 47/62 0.180 |

## Table B2. Same architecture, new training strategy (C1) vs base training strategy

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| C1 gated+face vs AMTF-Net v21 | 10 | +1.99 ± 3.62 | 6/4 | 0.158 | 0.378 | 156/129 0.123 |

## Table B3. Training-strategy ablation (remove-one from C3, repeat 1)

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| C3 mean+noface vs C3 +mirror | 5 | +3.97 ± 4.64 | 4/0 | 0.125 | 0.271 | 82/55 0.026 |
| C3 mean+noface vs C3 -affine | 5 | -0.59 ± 3.22 | 1/1 | 1.000 | 0.799 | 54/58 0.777 |
| C3 mean+noface vs C3 -handdrop | 5 | +2.06 ± 3.76 | 3/2 | 0.438 | 0.461 | 63/49 0.219 |
| C3 mean+noface vs C3 -masked resampling | 5 | +0.88 ± 1.76 | 2/1 | 0.500 | 0.495 | 40/34 0.561 |
| C3 mean+noface vs AMTF-Net v21 | 10 | +7.50 ± 3.30 | 10/0 | 0.002 | 0.004 | 212/110 < 0.001 |

## Table B5. Nested selection (repeat 1) vs v21 models

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| Nested selection + TTA vs AMTF-Net v21 | 5 | +10.00 ± 5.59 | 5/0 | 0.062 | 0.056 | 124/56 < 0.001 |
| Nested selection + TTA vs Transformer (base strategy) | 5 | +9.26 ± 4.37 | 5/0 | 0.062 | 0.034 | 115/52 < 0.001 |
| Nested selection + TTA vs BiLSTM (base strategy) | 5 | +12.21 ± 4.40 | 5/0 | 0.062 | 0.014 | 128/45 < 0.001 |
| Nested selection + TTA vs BiGRU (base strategy) | 5 | +11.18 ± 5.08 | 5/0 | 0.062 | 0.030 | 128/52 < 0.001 |
| Nested selection + TTA vs TCN (base strategy) | 5 | +13.82 ± 7.45 | 5/0 | 0.062 | 0.051 | 142/48 < 0.001 |
| Nested selection + TTA vs Ensemble of 5 (v21) | 5 | +6.47 ± 4.89 | 5/0 | 0.062 | 0.120 | 100/56 < 0.001 |
| Nested selection + TTA vs AMTF-Net++ (ensemble of C1-C4 + TTA) | 5 | -3.09 ± 3.80 | 1/3 | 0.250 | 0.292 | 32/53 0.029 |

## Table B4. Transformer+aug vs same model with base training strategy

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| Transformer+aug vs Transformer (base strategy) | 10 | +3.75 ± 3.37 | 8/2 | 0.012 | 0.093 | 177/126 0.004 |

## Table B4. BiGRU+aug vs same model with base training strategy

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| BiGRU+aug vs BiGRU (base strategy) | 10 | +9.56 ± 4.43 | 9/0 | 0.004 | 0.005 | 222/92 < 0.001 |

## Table B4. BiLSTM+aug vs same model with base training strategy

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| BiLSTM+aug vs BiLSTM (base strategy) | 10 | +9.63 ± 4.14 | 10/0 | 0.002 | 0.003 | 231/100 < 0.001 |

## Table B4. TCN+aug vs same model with base training strategy

| Comparison | Folds | ΔAcc (pp) mean ± SD | Wins/Losses | Wilcoxon p | Corrected t p | McNemar (ref only / other only) p |
|---|---|---|---|---|---|---|
| TCN+aug vs TCN (base strategy) | 10 | +12.94 ± 3.82 | 10/0 | 0.002 | < 0.001 | 257/81 < 0.001 |

## Nested selection: configuration chosen in each outer fold (inner 3-fold CV on training data only)

| Repeat | Fold | Selected | Inner accuracies | Outer acc | Outer acc + TTA |
|---|---|---|---|---|---|
| 1 | 1 | C4 mean+noface+part | C1 29.8, C2 33.1, C3 36.0, C4 43.0 | 40.4 | 43.4 |
| 1 | 2 | C4 mean+noface+part | C1 27.0, C2 29.6, C3 33.8, C4 40.3 | 59.6 | 60.3 |
| 1 | 3 | C3 mean+noface | C1 30.0, C2 33.3, C3 39.9, C4 38.2 | 46.3 | 45.6 |
| 1 | 4 | C4 mean+noface+part | C1 30.0, C2 31.8, C3 35.5, C4 41.9 | 57.4 | 54.4 |
| 1 | 5 | C4 mean+noface+part | C1 31.1, C2 31.3, C3 33.5, C4 38.2 | 58.8 | 60.3 |

## Table C. Same recognition pipeline under strict, standard and liberal (LEAKY) protocols

| Level | Protocol | What is done | Unit | Accuracy (%) | n |
|---|---|---|---|---|---|
| strict | Cross-style: test on natural-length | train on the other recording style (C3 mean+noface) | video | 6.0 | 1 |
| strict | Cross-style: test on fixed-length | train on the other recording style (C3 mean+noface) | video | 11.8 | 1 |
| strict | Leave-one-naming-group-out | session proxy, 4 groups, pooled (C3 mean+noface) | video | 30.8 | 1 |
| strict | Nested CV (5 outer folds) | configuration chosen on inner folds only; + TTA | video | 52.8 ± 8.0 | 5 |
| standard | Repeated stratified 5-fold × 2 | C3, single model, no TTA | video | 50.2 ± 4.4 | 10 |
| liberal | L1 global normalisation | standardisation statistics include test videos | video | 50.9 ± 4.1 | 5 |
| liberal | L2 oracle epoch | best test accuracy over epochs (every 5) | video | 51.3 ± 5.1 | 5 |
| liberal | L2b best configuration per test fold | max over 4 candidates chosen on test | video | 54.0 ± 4.1 | 10 |
| liberal | L5 frame-level split | single frames split at random | frame | 66.6 ± 0.4 | 5 |
| liberal | L4 clip-level split | 5 overlapping clips per video split at random | clip | 94.8 ± 0.8 | 5 |
| liberal | L3 augment-then-split | 5 augmented copies made before the split | copy | 99.8 ± 0.2 | 5 |
| liberal | L6 resubstitution | trained and tested on the same videos | video | 100.0 | 1 |
