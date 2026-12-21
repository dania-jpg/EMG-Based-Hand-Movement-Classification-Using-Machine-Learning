# EMG-Based-Hand-Movement-Classification-Using-Machine-Learning
uses surface electromyography (sEMG) signals and supervised machine learning to recognize five distinct hand movements

---

## Overview

**AI-HMA** uses surface electromyography (sEMG) signals and supervised machine learning to recognize five distinct hand movements for assistive rehabilitation applications targeting partial hand paralysis (hemiplegia).

This repository showcases the **end-to-end data and AI pipeline**:
1. **Data Collection** — Capturing labeled forearm sEMG signals across multiple recording sessions.
2. **Signal Preprocessing & Feature Extraction** — Fixed-window segmentation and time-domain feature engineering.
3. **Model Training & Evaluation** — Comparing **Random Forest**, **K-Nearest Neighbors (KNN)**, and **Support Vector Machine (SVM)** classifiers using stratified cross-validation and grid search hyperparameter tuning.

---

## Quick Results Summary

| Model | Test Accuracy | Mean 5-Fold CV Accuracy | Precision (Macro/Weighted) | Recall (Macro/Weighted) | F1-Score (Macro/Weighted) | Best Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** | **90.83%** | 84.79% | **0.91** | **0.91** | **0.91** | `n_estimators=200`, `max_depth=10`, `min_samples_split=5`, `max_features='sqrt'` |
| **KNN** | 86.67% | **86.88%** | 0.87 | 0.87 | 0.86 | `n_neighbors=9`, `weights='uniform'`, `metric='euclidean'` |
| **SVM** | 85.83% | 85.62% | 0.87 | 0.86 | 0.85 | `C=10`, `kernel='linear'`, `gamma='scale'` |

---

## 1. Data Collection

### Signal Acquisition Setup
Forearm muscle activity was captured using a 3-lead **AD8226-based EMG sensor** (which amplifies, rectifies, and filters the analog muscle signal) read through an analog input pin (`A1`) at a **115200 baud** serial rate and logged to CSV via Python (`src/data_collection/collect_emg_serial.py`).

Three surface electrodes were positioned on the forearm as follows:
- **Red (Mid-muscle):** Center of the target forearm muscle group.
- **Green (End-muscle):** One end of the forearm muscle group.
- **Yellow (Reference):** Neighboring bony / non-muscle area.

<p align="center">
  <img src="assets/electrode_placement.jpeg" alt="Forearm EMG Electrode Placement" width="320" />
</p>

### Recording Protocol
The Arduino acquisition sketch (`src/data_collection/record_emg_data.ino`) enforces a structured, balanced recording protocol:

| Parameter | Value |
| :--- | :--- |
| Hand Movements (Classes) | **5** (Labels `0`–`4`) |
| Repetitions per Movement per Session | **10** |
| Recording Duration per Repetition | **2 seconds** (followed by **5 s** rest) |
| Sampling Interval / Rate | **5 ms** delay (**200 Hz**) |
| Samples per Repetition | **400** |
| Samples per Movement per Session | **4,000** |
| Total Recording Sessions (`data_1.csv`–`data_6.csv`) | **6** |
| Total Samples per Movement | **24,000** |
| **Total Dataset Size** | **120,000 samples** (balanced, no missing values) |
| Serial Baud Rate | **115200 bps** |

Each CSV file in `data/raw/` (`data_1.csv` through `data_6.csv`) contains `20,000` rows with two columns:

```csv
EMG_Value,Label
90,0
76,0
73,0
...
```

### Target Hand Movements

| Label | Movement Description | Samples | Windows | Preview |
| :---: | :--- | :---: | :---: | :---: |
| `0` | **Rest** (baseline, no muscle activity) | 24,000 | 120 | <img src="assets/movement_0_rest.jpeg" width="110" alt="Rest" /> |
| `1` | **Thumb Up** | 24,000 | 120 | <img src="assets/movement_1_thumb_up.jpeg" width="110" alt="Thumb Up" /> |
| `2` | **Index & Middle Extension**, others flexed | 24,000 | 120 | <img src="assets/movement_2_index_middle.jpeg" width="110" alt="Index and Middle Extension" /> |
| `3` | **Thumb Flexion**, other four fingers extended | 24,000 | 120 | <img src="assets/movement_3_thumb_flexion.jpeg" width="110" alt="Thumb Flexion" /> |
| `4` | **Fist** (all fingers flexed together) | 24,000 | 120 | <img src="assets/movement_4_fist.jpeg" width="110" alt="Fist" /> |

> **Dataset Value Range:** Across all 6 CSV sessions (`120,000` rows), raw analog `EMG_Value` readings span `41` to `989`, with `4,000` samples per class in every session file and `0` missing values.

---

## 2. Data Processing Pipeline

The preprocessing pipeline converts the raw 1D EMG time series into structured, labeled feature vectors ready for machine learning.

```text
Raw CSV Sessions (6 × 20,000 rows = 120,000 samples)
        │
        ▼   src/preprocessing/windowing.py
Non-Overlapping Windowing (200 samples = 1 s @ 200 Hz, majority label)
        │
        ▼   data/processed/windowed_X.npy (600, 200) | windowed_y.npy (600,)
Time-Domain Feature Extraction (7 features per window)
        │
        ▼   data/processed/features.npy (600, 7) | labels.npy (600,)
Stratified 80/20 Train–Test Split (480 train / 120 test, random_state=42)
        │
        ▼   StandardScaler (fit on train set only, transform train & test)
Model Training & 5-Fold Stratified GridSearchCV
```

### Step 2.1: Windowing (`src/preprocessing/windowing.py`)
The continuous EMG stream from each session file is segmented into **non-overlapping windows of 200 samples** (1 second of muscle activity at 200 Hz). Each window is assigned the majority (mode) movement label within that window:

$$\text{Total Windows} = 6 \text{ sessions} \times \frac{20{,}000 \text{ samples}}{200 \text{ samples/window}} = \mathbf{600 \text{ windows}}$$

- `data/processed/windowed_X.npy` — shape `(600, 200)`, dtype `int64`
- `data/processed/windowed_y.npy` — shape `(600,)`, dtype `int64` (`120` windows per class)

### Step 2.2: Feature Extraction (`src/preprocessing/feature_extraction.py`)
Time-domain features were selected over frequency-domain and time-frequency features because they yielded stronger, more consistent classification performance with low computational cost. **Seven features** are computed for each 200-sample window $x = [x_1, x_2, \dots, x_n]$:

| Index | Feature | Code Formula | Description |
| :---: | :--- | :--- | :--- |
| `0` | **WL** (Waveform Length) | `np.sum(np.abs(np.diff(window)))` | Cumulative length of the waveform over the window; captures signal complexity and frequency content. |
| `1` | **VAV** (Variance) | `np.var(window)` | Signal variance measuring amplitude dispersion around the mean. |
| `2` | **STD** (Standard Deviation) | `np.std(window)` | Square root of variance; indicates spread of muscle activation amplitudes. |
| `3` | **RMS** (Root Mean Square) | `np.sqrt(np.mean(window ** 2))` | Quadratic mean; reflects signal power and contraction intensity. |
| `4` | **MAX** (Maximum Value) | `np.max(window)` | Peak EMG amplitude within the window. |
| `5` | **MAV** (Mean Absolute Value) | `np.mean(np.abs(window))` | Average magnitude of the signal across the window. |
| `6` | **LOG\_VAR** (Log-Variance) | `np.log(np.var(window) + 1e-6)` | Log-compressed variance; reduces outlier sensitivity and stabilizes non-stationary EMG variance. |

Output arrays:
- `data/processed/features.npy` — shape `(600, 7)`, dtype `float64`
- `data/processed/labels.npy` — shape `(600,)`, dtype `int64`

---

## 3. Model Training & Hyperparameter Tuning

All three classifiers share the same evaluation protocol (`src/training/`):

- **Train / Test Split:** Stratified **80% / 20%** split (`480` training windows / `120` test windows, `24` test samples per class, `random_state=42`).
- **Feature Scaling:** `StandardScaler` fit strictly on `X_train` and applied to both `X_train` and `X_test` (zero mean, unit variance).
- **Hyperparameter Optimization:** `GridSearchCV` using `StratifiedKFold(n_splits=5)` optimizing `accuracy`.
- **Robustness Check:** `cross_val_score` using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the scaled training set.
- **Metrics:** Test Accuracy, per-class Precision, Recall, F1-score, Confusion Matrix, and Feature Importance (Permutation Importance for KNN/SVM; Gini Importance for Random Forest).

### Hyperparameter Search Spaces

| Model | Script | Search Grid | Best Parameters |
| :--- | :--- | :--- | :--- |
| **KNN** | `train_knn.py` | `n_neighbors`: `[3, 5, 7, 9]`<br>`weights`: `['uniform', 'distance']`<br>`metric`: `['euclidean', 'manhattan', 'minkowski']` | `n_neighbors=9`, `weights='uniform'`, `metric='euclidean'` |
| **SVM** | `train_svm.py` | `C`: `[0.1, 1, 10]`<br>`kernel`: `['linear', 'rbf', 'poly']`<br>`gamma`: `['scale', 'auto']` | `C=10`, `kernel='linear'`, `gamma='scale'` |
| **Random Forest** | `train_random_forest.py` | `n_estimators`: `[200, 300]`<br>`max_depth`: `[None, 10, 20, 30]`<br>`min_samples_split`: `[2, 5]`<br>`max_features`: `['sqrt', 'log2']`<br>*(with `class_weight='balanced'`)* | `n_estimators=200`, `max_depth=10`, `min_samples_split=5`, `max_features='sqrt'` |

---

## 4. Detailed Model Results

### 4.1 Random Forest (Best Model)

- **Test Accuracy:** **`90.83%`** (`109 / 120` test windows correct)
- **5-Fold CV Scores:** `[81.25%, 84.33%, 82.29%, 88.42%, 87.46%]` — **Mean: `84.79%`**

| Class | Movement | Precision | Recall | F1-Score | Support |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | Rest | 1.00 | 1.00 | 1.00 | 24 |
| `1` | Thumb Up | 0.75 | 0.88 | 0.81 | 24 |
| `2` | Index & Middle Extension | 1.00 | 1.00 | 1.00 | 24 |
| `3` | Thumb Flexion (others ext.) | 0.84 | 0.67 | 0.74 | 24 |
| `4` | Fist | 0.96 | 1.00 | 0.98 | 24 |

| Confusion Matrix | Feature Importance |
| :---: | :---: |
| ![Random Forest Confusion Matrix](results/rf_confusion_matrix.png) | ![Random Forest Feature Importance](results/rf_feature_importance.png) |

**Key Insights:** `LOG_VAR`, `STD`, and `VAV` are the top three contributing features, followed by `RMS` and `WL`. `MAV` and `MAX` contribute the least.

---

### 4.2 K-Nearest Neighbors (KNN)

- **Test Accuracy:** **`86.67%`** (`104 / 120` test windows correct)
- **5-Fold CV Scores:** `[89.58%, 89.58%, 82.29%, 86.46%, 86.46%]` — **Mean: `86.88%`**

| Class | Movement | Precision | Recall | F1-Score | Support |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | Rest | 1.00 | 1.00 | 1.00 | 24 |
| `1` | Thumb Up | 0.65 | 0.83 | 0.73 | 24 |
| `2` | Index & Middle Extension | 1.00 | 1.00 | 1.00 | 24 |
| `3` | Thumb Flexion (others ext.) | 0.75 | 0.50 | 0.60 | 24 |
| `4` | Fist | 0.96 | 1.00 | 0.98 | 24 |

| Confusion Matrix | Permutation Feature Importance |
| :---: | :---: |
| ![KNN Confusion Matrix](results/knn_confusion_matrix.png) | ![KNN Feature Importance](results/knn_feature_importance.png) |

**Key Insights:** `LOG_VAR` dominates permutation importance (~0.30), followed by `WL` and `STD`. `VAV` has the lowest impact on KNN predictions.

---

### 4.3 Support Vector Machine (SVM)

- **Test Accuracy:** **`85.83%`** (`103 / 120` test windows correct)
- **5-Fold CV Scores:** `[85.42%, 84.38%, 83.33%, 85.42%, 89.58%]` — **Mean: `85.62%`**

| Class | Movement | Precision | Recall | F1-Score | Support |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | Rest | 1.00 | 1.00 | 1.00 | 24 |
| `1` | Thumb Up | 0.62 | 0.88 | 0.72 | 24 |
| `2` | Index & Middle Extension | 1.00 | 1.00 | 1.00 | 24 |
| `3` | Thumb Flexion (others ext.) | 0.77 | 0.42 | 0.54 | 24 |
| `4` | Fist | 0.96 | 1.00 | 0.98 | 24 |

| Confusion Matrix | Permutation Feature Importance |
| :---: | :---: |
| ![SVM Confusion Matrix](results/svm_confusion_matrix.png) | ![SVM Feature Importance](results/svm_feature_importance.png) |

**Key Insights:** `LOG_VAR` is again the most influential feature (~0.34), followed by `STD` and `WL`. `MAX` and `VAV` contribute the least.

---

### 4.4 Comparative Analysis & Error Pattern

1. **Best Overall Classifier:** **Random Forest** achieved the highest test accuracy (**`90.83%`**) and balanced F1-score (**`0.91`**), outperforming KNN (**`86.67%`**) and SVM (**`85.83%`**).
2. **Consistent Easy Classes:** All three models perfectly classified **Class 0 (Rest)** and **Class 2 (Index & Middle Extension)** (`F1 = 1.00`) and nearly perfectly classified **Class 4 (Fist)** (`F1 = 0.98`).
3. **Primary Error Source (`Class 1` vs `Class 3`):** Almost all misclassifications occur between **Thumb Up (`1`)** and **Thumb Flexion with other fingers extended (`3`)**, reflecting overlapping forearm EMG activation patterns captured by a single sensor channel. Random Forest reduced Class 3 errors significantly (`16/24` correct vs `12/24` for KNN and `10/24` for SVM).
4. **Most Informative Feature:** **`LOG_VAR` (Log-Variance)** ranked #1 in feature importance across **all three models**, confirming that log-compressing EMG variance provides strong robustness against non-stationary signal spikes.
5. **Cross-Validation Note:** KNN achieved the highest mean 5-fold CV accuracy on the training split (`86.88%`) compared to SVM (`85.62%`) and Random Forest (`84.79%`), while Random Forest generalized best on the held-out test set (`90.83%`).

### 4.5 Real-Time Inference Validation (Random Forest)
When deployed for live prediction on 200-sample incoming EMG windows, the Random Forest pipeline ran feature extraction, normalization, and prediction in **10–30 ms per window** (excluding the 1,000 ms signal acquisition window). Across 50 live test trials (10 repetitions per movement):
- **Class 0 (Rest):** 10 / 10 (`100%`)
- **Class 1 (Thumb Up):** 8 / 10 (`80%`)
- **Class 2 (Index & Middle Extension):** 10 / 10 (`100%`)
- **Class 3 (Thumb Flexion):** 7 / 10 (`70%`)
- **Class 4 (Fist):** 10 / 10 (`100%`)
- **Overall Live Accuracy:** **`90%`** (`45 / 50`)

---

## Repository Structure

```text
AI-HMA/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── data_1.csv              # Session 1 (20,000 samples, labels 0–4)
│   │   ├── data_2.csv              # Session 2 (20,000 samples, labels 0–4)
│   │   ├── data_3.csv              # Session 3 (20,000 samples, labels 0–4)
│   │   ├── data_4.csv              # Session 4 (20,000 samples, labels 0–4)
│   │   ├── data_5.csv              # Session 5 (20,000 samples, labels 0–4)
│   │   └── data_6.csv              # Session 6 (20,000 samples, labels 0–4)
│   └── processed/
│       ├── windowed_X.npy          # Segmented windows (600, 200)
│       ├── windowed_y.npy          # Window labels (600,)
│       ├── features.npy            # Extracted time-domain features (600, 7)
│       └── labels.npy              # Feature labels (600,)
├── src/
│   ├── data_collection/
│   │   ├── record_emg_data.ino     # 5-class Arduino EMG recording sketch (200 Hz)
│   │   └── collect_emg_serial.py   # Python serial logger to CSV
│   ├── preprocessing/
│   │   ├── windowing.py            # Non-overlapping 200-sample windowing
│   │   └── feature_extraction.py   # 7 time-domain EMG features
│   └── training/
│       ├── train_knn.py            # KNN training, GridSearchCV & evaluation
│       ├── train_svm.py            # SVM training, GridSearchCV & evaluation
│       └── train_random_forest.py  # Random Forest training, eval & model saving
├── results/
│   ├── knn_confusion_matrix.png
│   ├── knn_feature_importance.png
│   ├── svm_confusion_matrix.png
│   ├── svm_feature_importance.png
│   ├── rf_confusion_matrix.png
│   └── rf_feature_importance.png
├── assets/
│   ├── electrode_placement.jpeg
│   ├── movement_0_rest.jpeg
│   ├── movement_1_thumb_up.jpeg
│   ├── movement_2_index_middle.jpeg
│   ├── movement_3_thumb_flexion.jpeg
│   └── movement_4_fist.jpeg
└── models/                         # Saved .pkl model & scaler output directory
```

---

## Limitations & Future Work

- Single-channel sEMG limits separability between overlapping thumb/finger postures (notably Class 1 vs. Class 3); multi-channel EMG acquisition could improve discrimination.
- Data were collected in a controlled single-subject setting; inter-subject generalization and electrode-placement robustness remain open challenges.
- Exploring frequency/time-frequency features, sliding overlapping windows for lower latency, and deep learning architectures (e.g., 1D-CNN / InceptionTime) are promising next steps.
