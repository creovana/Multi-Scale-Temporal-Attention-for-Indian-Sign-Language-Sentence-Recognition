# AMTF-Net++ — keypoint-based ISL sentence recognition and a strict-to-liberal evaluation study on ISL-CSLTR

Code, raw runs and analysis scripts for the paper

> Yogeesh M and Guruprasad S, *AMTF-Net++: Keypoint-Based Multi-Scale Temporal Attention for Indian Sign Language
> Sentence Recognition, with a Strict-to-Liberal Evaluation Study on ISL-CSLTR*, International Journal of
> Intelligent Engineering and Systems (IJIES), paper ID 20267503 (revised version).

Every number, table and figure in the revised manuscript can be regenerated from this package. The saved
per-video predictions and test logits mean that **all statistics and tables can be reproduced without retraining**
(step 4); retraining from the landmark features (steps 1–3) reproduces the runs themselves.

---

## 1. Contents

| Path | What it is |
|---|---|
| `extract_v2_kaggle.py` | Optional improved MediaPipe extraction (Kaggle). **Not** used for the paper's results, which use the publicly distributed Kaggle features (see §3). |
| `isl_cv.py` | Core library (base AMTF-Net, "v21"): preprocessing, models (AMTF-KP = base AMTF-Net, Transformer, BiLSTM, BiGRU, TCN), base training strategy, metrics (accuracy, macro P/R/F1, WER), statistics. |
| `run_one.py`, `run_all.sh` | Base-strategy runs: 5 models + 5 remove-one ablations on the 10 standard folds. |
| `isl_analyse.py` | Base-model tables, non-deep baselines (1-NN, logistic regression), majority vote, figures → `results/`. |
| `improve_cv.py` | Hand-interpolation experiment (negative result). |
| `isl_v22.py` | AMTF-Net++: structured landmarks, missing-aware resampling (MATR), LGA-HD augmentation, part-wise encoder (PWE), test-time augmentation, configurations C1–C4, nested selection. |
| `run_v22.py`, `run_all_v22.sh` | One (protocol, configuration) run / the full study queue: standard, nested, style, naming, and the leaky L1–L6. |
| `dev_v22.py` | Development split (seed 2026) used to choose training-strategy components (Table 4). |
| `analyse_v22.py`, `extra_v22.py` | Merge runs into the v22 tables, ensembles, protocol ladder, sizes/FLOPs and figures → `results_v22/`. |
| `revision/revision_stats_v22.py` | **Revision analyses** (no retraining): Table 6 statistics with 95 % CI and Holm adjustment, Supplementary Tables S1–S2, Table 7 hold-out analysis, equal-budget baseline ensemble, leaky clip/copy → video aggregation → `results_revision/`. |
| `revision/time_mediapipe.py` | Measures MediaPipe landmark-extraction time per frame (Section 5.7, Table 11). |
| `results/` | Outputs of the base-model study (per-fold metrics and per-video predictions of 100 fold trainings). |
| `runs_v22/` | Raw v22 runs: `spec.json`, `fold_metrics.csv`, `predictions.csv`, `log.txt` and test logits (`logits_r{repeat}f{fold}.npy`, `logits_tta_…npy`) of every run; `runs_v22/dev/` = development record. |
| `results_v22/` | Merged v22 tables (`v22_tables.md`), every quoted value (`v22_numbers.json`), all per-video predictions. |
| `results_revision/` | Outputs of `revision_stats_v22.py` (see §6). |

## 2. Requirements

Python ≥ 3.9 and

    pip install torch numpy pandas scipy scikit-learn matplotlib
    pip install mediapipe opencv-python-headless tqdm      # only for landmark extraction / timing

A GPU is not required. On one CPU core one AMTF-Net++ configuration takes about 4 minutes per fold
(median 242–262 s); the baselines 98–192 s per fold. Runs are deterministic on CPU for a given seed.

## 3. Data

* Corpus: ISL-CSLTR (Elakkiya & Natarajan, Mendeley Data, doi:10.17632/kcmpdxky7p.1), sentence-level videos.
* Input to this code: one `<sentence_label>__<video_name>.npy` per video, shape *(frames × 1662)* =
  pose 33 × 4 | face 468 × 3 | left hand 21 × 3 | right hand 21 × 3 (MediaPipe), as distributed with the Kaggle
  version of the corpus. The layout is MediaPipe Holistic output with face refinement disabled
  (468 face points); the package version and thresholds of that extraction are not documented by the distributor
  (Holistic defaults: detection/tracking confidence 0.5, model complexity 1).
* Files that are not 2-D arrays with 1,662 columns and ≥ 2 frames are skipped (2 videos); sentences with < 5 videos
  are dropped (3 sentences, 5 videos) → **680 videos, 98 sentences**.
* Retained joints: pose 0–24; face-mesh 0, 1, 4, 13, 14, 17, 33, 37, 61, 70, 78, 105, 133, 263, 267, 291, 300, 308,
  334, 362; both hands (21 each). Feature dimension D = 778 with face, 658 without.
* Recording style and naming group (used only for the strict hold-outs, never as model input) are derived from the
  file name and frame count in `isl_v22.video_meta`.

## 4. Reproducing the paper

### Step 1 (optional) — landmark extraction
Use the distributed features, or extract your own (Kaggle):

    python extract_v2_kaggle.py --video_dir ".../Videos_Sentence_Level" --out ./features

### Step 2 — base-strategy runs (base AMTF-Net and baselines, Tables 5 and 10 upper)

    ./run_all.sh ./features ./results/runs 2 60          # FEATURES RUNS N_WORKERS EPOCHS
    python isl_analyse.py ./results/runs ./results ./features

### Step 3 — AMTF-Net++ and all protocols (Tables 4–11)

    python dev_v22.py --data ./features --out ./runs_v22/dev --variants D0,D1,D2,D3,D4,D5,D6,D8,D10
    ./run_all_v22.sh ./features ./runs_v22 2              # about 9 h on 2 CPU cores
    python analyse_v22.py results/runs runs_v22 results_v22
    python extra_v22.py ./features results_v22

### Step 4 — revision analyses (no retraining; uses the saved predictions and logits)

    python revision/revision_stats_v22.py . results_revision

### Step 5 — MediaPipe timing (run where the features were extracted)

    python revision/time_mediapipe.py --video_dir ".../Videos_Sentence_Level" --n_videos 20

## 5. Where each table / figure comes from

| Manuscript item | Produced by | File |
|---|---|---|
| Table 2 (data), Figure 6 | `extra_v22.py`, `isl_analyse.py` | `results/figures/F7_dataset.png`, `results_v22/v22_numbers.json` |
| Table 4 (development record) | `dev_v22.py` | `runs_v22/dev/*.json` |
| Table 5 (standard protocol) | `analyse_v22.py` (+ equal-budget row: `revision_stats_v22.py`) | `results_v22/v22_tables.md` (Table A), `results_revision/equal_budget_ensemble.csv` |
| Table 6 (paired tests, CI, Holm) | `revision_stats_v22.py` | `results_revision/S1_per_fold_differences.csv` |
| Supplementary Table S1 / S2 | `revision_stats_v22.py` | `S1_per_fold_differences.csv`, `S2_mcnemar_per_repeat.csv` |
| Table 7 (strict hold-outs) | `run_v22.py` (style, naming, nested) + `revision_stats_v22.py` | `results_revision/table7_holdouts.csv` |
| Table 8, Figure 4 (protocols) | `analyse_v22.py` (+ aggregation: `revision_stats_v22.py`) | `results_v22/v22_protocol_ladder.csv`, `results_revision/leaky_video_aggregation.csv` |
| Table 10 (ablations) | `isl_analyse.py`, `analyse_v22.py` | `results/`, `results_v22/v22_tables.md` (Table B3) |
| Table 11 (size, FLOPs, time) | `extra_v22.py`, `time_mediapipe.py` | `results_v22/v22_numbers.json` |
| Figures 2, 3, 5 | `analyse_v22.py`, `extra_v22.py` | `results_v22/figures/` |

## 6. Protocol details

* **Standard (S):** RepeatedStratifiedKFold, 5 folds × 2 repeats, seed 42 (≈ 544 train / 136 test videos); network seed
  42 + 100·repeat + fold, identical for every model. 60 epochs, AdamW (lr 1e-3, wd 1e-2), one-cycle, batch 32, label
  smoothing 0.1, gradient clipping 5, no early stopping. Standardisation statistics from training folds only.
* **Configurations:** C1 gate + face, C2 mean + face, C3 mean without face, C4 = C3 + part-wise encoder. TTA views:
  full, 90 % start/centre/end, 80 % centre (ℓ = round(ρ·64) = 58 / 51 frames). MC-LLE = mean log-probability over
  4 configurations × 5 views.
* **Strict:** T1 nested CV on the 5 outer folds of repeat 1 (3 inner stratified folds); T2 cross-recording-style;
  T3 leave-one-naming-group-out. In T2/T3 only test videos whose sentence occurs in training are scored.
* **Liberal (LEAKY — never report as model accuracy):** L1 global normalisation, L2 oracle epoch (every 5 epochs),
  L2b best of C1–C4 per test fold (10 folds), L3 5 augmented copies + original split at random (20 epochs),
  L4 5 overlapping 60 % clips split at random (20 epochs), L5 random frame split with a per-frame MLP (20 epochs),
  L6 train = test on all 680 videos.
* **Statistics:** primary = Nadeau–Bengio corrected resampled t-test (n_te/n_tr = 136/544) with 95 % CI and Holm
  adjustment over 15 comparisons; Wilcoxon on per-fold correct counts and exact McNemar per repeat are secondary.

## 7. Revision results in brief (`results_revision/`)

* AMTF-Net++ ensemble 55.8 ± 4.3 %; equal-budget ensemble of the four baselines trained the same way 56.3 ± 4.2 %
  (difference −0.51 pp, 95 % CI −5.25 to 4.22, p = 0.81).
* Gain over the base AMTF-Net +13.09 pp (95 % CI 7.76 to 18.41, Holm-adjusted p = 0.004).
* Strict hold-outs vs the standard-protocol accuracy on the same videos: fixed-length 11.8 vs 26.2 %, natural-length
  6.0 vs 59.2 %, pooled naming groups 30.8 vs 52.3 %.
* Leaky predictions aggregated to source videos: L4 95.4 ± 0.8 %, L3 99.8 ± 0.2 %.

## 8. Notes

* Signer IDs are not available in the corpus; folds are video-level. `isl_cv.py --signer-map signers.csv`
  (columns `file,signer`) switches to signer-disjoint GroupKFold if such a map becomes available.
* PyTorch's FLOP counter does not count the fused LSTM kernel; the BiLSTM FLOPs in the paper add the recurrent
  operations analytically (0.099 GFLOPs at D = 778).
* The docstring of `isl_v22.py` says D = 718 without face; the correct value, used everywhere in the code, is 658.

## 9. License and citation

Released under the Apache License 2.0 (add the `LICENSE` file when creating the repository, e.g. by choosing
"Apache License 2.0" on GitHub). If you use this code, please cite the paper above and the ISL-CSLTR corpus.
