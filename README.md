# Covertype Classification: Tabular Data Analysis & Classification Project

Data Science course project. We predict the **forest cover type** (7 classes) of a 30 m × 30 m
land cell from its cartographic features (elevation, slope, distances to water/roads/fire points,
soil type, wilderness area), using the
[UCI Covertype dataset](https://archive.ics.uci.edu/dataset/31/covertype).

The pipeline covers data quality checks, injected missingness with advanced imputation (MICE vs. median),
two synthetic data generators (SMOTENC, CTGAN) with fidelity and utility evaluation, and a model comparison:
**Perceptron → CatBoost → TabNet**. Presentation: 24 December 2026.

Where each requirement of the project brief is met: [`docs/RUBRIC_CHECKLIST.md`](docs/RUBRIC_CHECKLIST.md).
Presentation slides: [`docs/Covertype_Presentation.pdf`](docs/Covertype_Presentation.pdf).

## Results

Test set (7,500 rows), each model trained on the original data and with SMOTENC or CTGAN rows added.
Main metric: **macro F1** (all 7 classes weigh the same; accuracy would be dominated by the two large classes).

| Model | Training data | Macro F1 | Weighted F1 | ROC-AUC (macro) | PR-AUC (macro) | Cottonwood recall |
|---|---|---|---|---|---|---|
| Perceptron | original | 0.440 | 0.581 | 0.865 | 0.440 | 0.69 |
| Perceptron | + SMOTENC | 0.380 | 0.497 | 0.837 | 0.383 | 0.80 |
| Perceptron | + CTGAN | 0.322 | 0.498 | 0.793 | 0.354 | 0.54 |
| **CatBoost** | **original** | **0.640** | 0.743 | **0.948** | **0.684** | 0.49 |
| CatBoost | + SMOTENC | 0.623 | 0.747 | 0.949 | 0.676 | 0.46 |
| CatBoost | + CTGAN | 0.613 | 0.747 | 0.944 | 0.652 | 0.54 |
| TabNet | original | 0.567 | 0.667 | 0.923 | 0.613 | 0.71 |
| TabNet | + SMOTENC | 0.612 | 0.722 | 0.935 | 0.625 | 0.63 |
| TabNet | + CTGAN | 0.593 | 0.734 | 0.941 | 0.631 | 0.49 |

Full table: `results/metrics/summary.csv` (notebook `12_final_comparison`).

- **CatBoost on the original data is the best model** (macro F1 0.640).
- **Synthetic data helped only TabNet** (0.567 → 0.612 with SMOTENC); it lowered the Perceptron and CatBoost.
- **Fidelity predicted utility:** SMOTENC is closer to the real data (mean KS 0.048 vs. 0.152 for CTGAN) and
  more useful: CatBoost trained only on synthetic rows keeps 94 % of the real-data macro F1 with SMOTENC,
  51 % with CTGAN (TSTR vs. TRTR, classes 2–6).
- ROC-AUC is high for every model; PR-AUC separates them.

### Diagnostic plots

| # | Plot | File |
|---|---|---|
| 1 | Missingness heatmap (+ matrix, NaN share per column) | [`figures/01_missingness_heatmap.png`](figures/01_missingness_heatmap.png) |
| 2 | Real vs. synthetic distributions (KDE + categorical) | [`figures/02_real_vs_synth_kde.png`](figures/02_real_vs_synth_kde.png) |
| 3 | Correlation difference matrix | [`figures/03_corr_diff.png`](figures/03_corr_diff.png) |
| 4 | Feature importance (CatBoost, TabNet) + TabNet attention masks | [`figures/04_importance_masks.png`](figures/04_importance_masks.png) |
| 5 | ROC and precision–recall curves | [`figures/05_roc_pr.png`](figures/05_roc_pr.png) |
| 6 | Normalized confusion matrices, 3 models × 3 training sets | [`figures/06_confusion_grid.png`](figures/06_confusion_grid.png) |

## Notebooks (run in this order)

| Notebook | Owner | What it does |
|---|---|---|
| `01_Data_Exploration` | Yağmur | Data quality (outliers, duplicates, one-hot checks), class balance, stratified 70/15/15 split |
| `02_Student1_Preprocessing` | Yağmur | 50k working sample, MCAR missingness, median vs. MICE, clipping, scaling (fit on train only) |
| `03_Student1_Synthetic_Data` | Yağmur | SMOTENC and CTGAN (classes 2–6 → 3,000 rows each), KS / TVD fidelity |
| `04_perceptron` | Buse | Perceptron baseline, learning-rate grid, test predictions |
| `05_catboost` | Buse | CatBoost with Optuna + stratified 3-fold CV, feature importance, test predictions |
| `06_tabnet_prototype` | İclal | TabNet setup check, timing for the tuning budget |
| `07_tabnet_train_tune` | İclal | TabNet baseline, Optuna over Nd/Na, steps, gamma, sparsity; loss curves |
| `09_classical_on_synthetic` | Buse | Perceptron and CatBoost on synthetic data, TSTR vs. TRTR |
| `10_tabnet_on_synthetic` | İclal | TabNet on original / SMOTENC / CTGAN, test predictions, attention masks |
| `11_diagnostic_plots` | İclal | The 6 diagnostic plots |
| `12_final_comparison` | İclal | Final metrics table, effect of synthetic data, fidelity vs. utility |

There is no notebook `08`: the diagnostic plots first planned as `08` became `11`, after the synthetic-data steps. Notebooks 04–12 read the shared files in `data/`,
so they can be run without re-running 01–03.

## Team

| Role | Member | Responsibilities |
|---|---|---|
| Student 1: Data Architect & Quality Specialist | Yağmur | Data quality, missing-value injection & imputation, scaling, synthetic data (SMOTENC, CTGAN) & fidelity metrics, oral presentation |
| Student 2: Classical & Tree-Based Model Specialist | Buse | Perceptron baseline, CatBoost + hyperparameter tuning & cross-validation, feature importance, TSTR/TRTR |
| Student 3: TabNet & Comparative Analytics Specialist | İclal | TabNet training & tuning, all 6 diagnostic plots, final model comparison |

## Dataset constraints (course requirements)

| Requirement | Our setting |
|---|---|
| ≥ 20,000 instances | 50,000 (stratified sample of 581,012) |
| ≥ 20 features, ≥ 30 % categorical | 54 features: 10 numerical + 44 one-hot (4 wilderness, 40 soil) |
| ≥ 5 % missing values | 5.56 %: MCAR, 30 % of each of the 10 numeric columns |
| Imbalance ≥ 1:3 or ≥ 3 classes | 7 classes, smallest ≈ 0.5 % (largest : smallest ≈ 103 : 1) |

## Repository structure

```
data/
  raw/          original data (not in git)
  splits/       shared train/val/test indices          (Student 1)
  missing/      dataset with injected NaNs             (Student 1)
  processed/    imputed + scaled train/val/test        (Student 1)
  synthetic/    SMOTENC / CTGAN datasets               (Student 1)
notebooks/      one notebook per task, numbered
src/            shared code (config, data loading, prediction files)
results/
  preds/        test predictions per model × training data
  importance/   feature importances
  tabnet/       TabNet histories, masks, tuning results
  metrics/      summary tables
figures/        the 6 mandatory diagnostic plots + TabNet loss / Optuna plots
models/         saved models (not in git)
docs/           presentation slides (PDF), rubric checklist
```

Shared code: `src/config.py` (seed, paths, file names, class names, feature order),
`src/data_io.py` (`load_split`, `load_processed`, `load_missing`) and
`src/evaluation.py` (`save_predictions` / `load_predictions`: one prediction-file format for all models).

### Shared data files (Student 1)

| File | Content |
|---|---|
| `data/splits/covtype_split_indices.npz` | Stratified 70/15/15 split of all 581,012 rows (`train_idx`, `val_idx`, `test_idx` = original row numbers) |
| `data/splits/covtype_working_50k_indices.npz` | **Working split**: 35,000 / 7,500 / 7,500 rows, each drawn (stratified) from the matching full partition |
| `data/missing/covtype_missing_50k.npz` | NaN-injected, not imputed (`X_{train,val,test}_missing`) |
| `data/processed/covtype_processed_50k.npz` | Imputed data: `X_{part}_unscaled`, `X_{part}_scaled`, `y_{part}` (0–6), `{part}_idx`, `feature_names` |
| `data/synthetic/covtype_smotenc_50k.npz` | Real train (first 35,000 rows) + SMOTENC rows: `X_train_unscaled`, `y_train`, `is_synthetic`, `feature_names` |
| `data/synthetic/covtype_ctgan_50k.npz` | Real train (first 35,000 rows) + CTGAN rows, same keys |

Synthetic files hold unscaled features only; `load_synthetic(method, scaled=True)` scales them with the
real-train scaler. Validation and test sets always come from `load_processed()`.

### Shared conventions

- Random seed: `RANDOM_STATE = 42` everywhere.
- Labels: original 1–7 mapped to **0–6** (0 Spruce/Fir, 1 Lodgepole Pine, 2 Ponderosa Pine,
  3 Cottonwood/Willow, 4 Aspen, 5 Douglas-fir, 6 Krummholz).
- Prediction files: `results/preds/{model}_{original|smotenc|ctgan}_test.csv` with columns
  `row_id, y_true, y_pred, score_0 … score_6, score_type`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook
```

## Workflow

- Each member works on their own branch (`yagmur`, `buse`, `iclal`) and opens a pull request into `main`.
- Large files (raw data, models) are not committed. They can be regenerated by the notebooks.
- Before a pull request: **Restart & Run All** the notebook. Code style: `flake8` (settings in `.flake8`, max line length 120).
