# Rubric checklist

Where each requirement of the project brief is met in this repository.
Notebooks are in `notebooks/`, figures in `figures/`, result tables in `results/`.

## Mandatory constraints

| Requirement | Our value | Evidence |
|---|---|---|
| ≥ 20,000 instances | 50,000 (stratified sample of 581,012): 35,000 train / 7,500 val / 7,500 test | `01_Data_Exploration`, `02_Student1_Preprocessing`, `data/splits/` |
| ≥ 20 features, ≥ 30 % categorical | 54 features: 10 numeric + 44 one-hot (4 wilderness, 40 soil) = 81 % categorical | `01_Data_Exploration` |
| ≥ 5 % missing values | MCAR, 30 % of each of the 10 numeric columns → 5.56 % of all cells | `02_Student1_Preprocessing`, `results/metrics/missingness_by_column.csv`, Plot 1 |
| Imbalance ≥ 1:3 or ≥ 3 classes | 7 classes; largest : smallest = 17,066 : 165 ≈ 103 : 1 in train | `01_Data_Exploration` |

## 1 · Data quality, advanced MVI and preprocessing (20 pts)

| Item | Evidence |
|---|---|
| Outliers, duplicates, structural anomalies | `01_Data_Exploration`: IQR outlier counts, `duplicated()`, one-hot columns checked to be 0/1. `02_Student1_Preprocessing`: imputed values clipped to the valid training range (`Aspect` wrapped to 0–360) |
| Advanced MVI vs. a naive baseline | `02_Student1_Preprocessing`: median vs. MICE (`IterativeImputer`), error on the masked cells → `results/metrics/mvi_comparison.csv`; MICE better on 9 of 10 columns |
| Scaling and encoding without leakage | `02_Student1_Preprocessing`: imputer and `StandardScaler` are fit on train only, val/test use `transform`. Synthetic rows are scaled with the real-train scaler (`src/data_io.py`). Labels 1–7 mapped to 0–6 |

## 2 · Synthetic data and fidelity (10 pts)

| Item | Evidence |
|---|---|
| Two distinct generators | `03_Student1_Synthetic_Data`: SMOTENC (imblearn) and CTGAN (sdv, 100 epochs); classes 2–6 raised to 3,000 rows each → `data/synthetic/` |
| Statistical fidelity | KS statistic per numeric column, TVD for one-hot groups, correlation difference → `results/metrics/real_vs_synth_ks_tvd.csv`, `corr_diff_summary.csv`, `synthetic_quality_comparison.csv` |
| ML utility (TSTR vs. TRTR) | `09_classical_on_synthetic`: CatBoost trained on real / SMOTENC-only / CTGAN-only rows, tested on real → `results/metrics/tstr_trtr.csv` |
| Real vs. synthetic plots, correlation difference heatmap | Plots 2 and 3 (`11_diagnostic_plots`) |

## 3 · Model engineering and optimisation (20 pts)

| Item | Evidence |
|---|---|
| Perceptron: setup, learning-rate adjustment, baseline tracking | `04_perceptron`: grid over `eta0` × penalty × `max_iter` (24 settings), `class_weight="balanced"` → `results/metrics/perceptron_tuning.csv` |
| GBDT: Optuna, cross-validation, feature importance | `05_catboost`: Optuna (30 trials, TPE) with stratified 3-fold CV on macro F1 → `catboost_trials.csv`, `catboost_best_params.json`, `results/importance/catboost_importance.csv` |
| TabNet: pytorch-tabnet, tuning of masks / steps (Nd, Na), loss curves | `06_tabnet_prototype` (setup), `07_tabnet_train_tune`: Optuna (20 trials) over `n_d = n_a`, `n_steps`, `gamma`, `lambda_sparse`, `mask_type`, learning rate, batch size; early stopping on validation macro F1 → `results/tabnet/`, `figures/07_*` |
| All models on original, SMOTENC and CTGAN data | `05_catboost`, `09_classical_on_synthetic`, `10_tabnet_on_synthetic` → `results/preds/` (9 prediction files, one shared format) |

## 4 · Mandatory plots and evaluation (10 pts)

| Plot | File | Notebook |
|---|---|---|
| 1 · Missingness heatmap | `figures/01_missingness_heatmap.png` (+ `01_missingness_matrix.png`, `01_missingness_bar.png`) | `11_diagnostic_plots` |
| 2 · Real vs. synthetic distributions | `figures/02_real_vs_synth_kde.png`, `02_real_vs_synth_categorical.png` | `11_diagnostic_plots` |
| 3 · Correlation difference matrix | `figures/03_corr_diff.png` | `11_diagnostic_plots` |
| 4 · TabNet masks + GBDT importance | `figures/04_importance_masks.png` | `10_tabnet_on_synthetic` (`explain()`), `11_diagnostic_plots` |
| 5 · ROC and precision–recall curves | `figures/05_roc_pr.png` | `11_diagnostic_plots` |
| 6 · Confusion matrix grid (3 models) | `figures/06_confusion_grid.png` | `11_diagnostic_plots` |

| Item | Evidence |
|---|---|
| Macro / weighted F1, ROC-AUC, PR-AUC instead of accuracy | `12_final_comparison` → `results/metrics/summary.csv` (accuracy kept for information only), `roc_pr_auc.csv`, `synthetic_effect.csv` |

## 5 · Code defense, presentation and repository hygiene (40 pts)

| Item | Evidence |
|---|---|
| Oral presentation (Student 1), code defense (Students 2 & 3) | Live, on 24 December 2026 |
| Reproducibility | `RANDOM_STATE = 42` everywhere; shared paths and file names in `src/config.py`; every notebook runs top to bottom without errors |
| Repository organisation | One numbered notebook per task (there is no `08`), shared code in `src/`, results and figures saved by the notebooks; raw data and models are not committed (`.gitignore`) |
| Code style | `.flake8` (max line length 120); no code line longer than 120 characters |
