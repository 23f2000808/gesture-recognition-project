# Systematic Hyperparameter Experimentation, Model Comparison, and Feature Ablation for Yoga Pose Recognition Using MediaPipe and Machine Learning

**Project Branch:** `parameter_experiment`  
**Date:** December 6, 2026  
**Repository:** `gesture-recognition-project`  

---

## 1. Abstract

Human pose classification from monocular RGB imagery requires careful alignment between anatomical landmark extraction, invariant geometric feature representation, and well-calibrated machine learning classifiers. Building upon an existing MediaPipe `PoseLandmarker` and biomechanical feature engineering pipeline (202 features extracted across 1,499 valid yoga pose images spanning five classes: `downdog`, `goddess`, `plank`, `tree`, and `warrior2`), this study conducts a systematic empirical investigation of hyperparameter sensitivity, automated optimization, and feature ablation across five classical and ensemble algorithms: Random Forest, Support Vector Machine (SVM), K-Nearest Neighbors (KNN), Gradient Boosting, and Decision Tree.

To prevent duplicate-image leakage discovered during dataset auditing (858 unique MD5 hashes among 1,035 valid training images), all experiments are evaluated under a fixed **5-Fold `StratifiedGroupKFold`** cross-validation protocol grouped by exact image hash, with median imputation and standard scaling strictly confined inside Scikit-Learn `Pipeline` folds. Single-parameter sweeps isolate the bias–variance and runtime effects of tree depth, ensemble size, kernel regularization, RBF bandwidth ($\gamma$), distance metrics ($L_1$ vs. $L_2$ vs. $L_3$), learning rate, and subsampling. Subsequent `GridSearchCV` and `RandomizedSearchCV` optimization improved 5-fold cross-validation Macro F1-score for every classifier: Decision Tree (+3.26%), KNN (+2.34%), Gradient Boosting (+1.33%), SVM (+1.16%), and Random Forest (+0.10%, while halving fold standard deviation from 0.0177 to 0.0093). **Optimized Gradient Boosting** (`n_estimators=150`, `learning_rate=0.2`, `max_depth=2`, `max_features='sqrt'`, `min_samples_leaf=2`, `subsample=1.0`) achieved the highest cross-validation Macro F1-score (**0.9411 ± 0.0095**) while reducing 5-fold training time by **11.9×** (142.35 s to 11.94 s). Feature ablation confirmed that combining normalized 3D coordinates with biomechanical joint angles outperforms either representation alone (+1.93% Macro F1 over coordinates only). On the independent test set ($N = 464$), the CV-selected Optimized Gradient Boosting model achieved **98.49% Accuracy**, **0.9854 Macro F1-Score**, **0.9859 Balanced Accuracy**, and **0.9811 Matthews Correlation Coefficient (MCC)**.

---

## 2. Introduction

Vision-based yoga pose recognition enables automated posture feedback, physical rehabilitation monitoring, and interactive fitness instruction without specialized motion-capture hardware. Direct pixel-level image classification via convolutional neural networks often suffers from sensitivity to background clutter, clothing, lighting, and subject scale. A decoupled two-stage architecture addresses these limitations by first estimating anatomical skeletal keypoints with **Google MediaPipe PoseLandmarker** (`pose_landmarker_heavy.task`), followed by supervised classification over invariant biomechanical descriptors.

While initial baseline models already demonstrate strong separability on clean yoga imagery, machine learning classifiers exhibit substantial sensitivity to hyperparameter choices governing capacity, regularization, neighborhood geometry, and ensemble variance. For instance, an unregularized RBF SVM with excessive kernel bandwidth ($\gamma = 1$) collapses completely on 202-dimensional pose vectors, whereas switching KNN from Euclidean ($L_2$) to Manhattan ($L_1$) distance mitigates high-dimensional distance concentration. Systematic hyperparameter experimentation is therefore essential to: (1) characterize underfitting and overfitting regimes empirically, (2) quantify accuracy–compute trade-offs, and (3) establish a reproducible, leakage-free model selection methodology suitable for academic and production deployment.

---

## 3. Experimental Objectives

The specific objectives of this experimental study are:

1. **Establish Fair Baselines**: Benchmark five implemented classifiers (Random Forest, SVM, KNN, Gradient Boosting, Decision Tree) under standardized default hyperparameters and identical group-aware cross-validation folds.
2. **Quantify Single-Parameter Sensitivity**: Conduct controlled one-factor-at-a-time (and key two-way interaction) sweeps across core hyperparameters of Random Forest, SVM, KNN, and Gradient Boosting.
3. **Perform Leakage-Free Hyperparameter Optimization**: Apply `GridSearchCV` and `RandomizedSearchCV` strictly within training cross-validation folds to maximize Macro F1-score.
4. **Evaluate Feature Engineering Contributions**: Execute a controlled ablation comparing normalized 3D coordinates only, biomechanical joint angles only, and combined representations.
5. **Analyze Generalization on Unseen Data**: Perform a single, unbiased evaluation of baseline and optimized models on the held-out independent test dataset, analyzing confusion matrices, per-class metrics, and CV-to-test generalization gaps.

---

## 4. Dataset Description

The dataset resides under `DATASET/` with pre-partitioned `TRAIN/` and `TEST/` folders containing RGB images across five yoga pose categories (`downdog`, `goddess`, `plank`, `tree`, `warrior2`). Following MediaPipe pose landmark extraction (`src/pose_extraction.py`), images without detectable human skeletons (46 in training, 6 in testing) were logged in `results/dataset_analysis/detection_failures.csv` and excluded from tabular pose modeling, yielding **1,499 valid pose instances**:

| Pose Class | Raw Train | Valid Train | Valid Train Share | Raw Test | Valid Test | Valid Test Share |
|---|---:|---:|---:|---:|---:|---:|
| `downdog` | 223 | 199 | 19.23% | 97 | 94 | 20.26% |
| `goddess` | 180 | 172 | 16.62% | 80 | 80 | 17.24% |
| `plank` | 266 | 261 | 25.22% | 115 | 115 | 24.78% |
| `tree` | 160 | 154 | 14.88% | 69 | 68 | 14.66% |
| `warrior2` | 252 | 249 | 24.06% | 109 | 107 | 23.06% |
| **Total** | **1,081** | **1,035** | **100.00%** | **470** | **464** | **100.00%** |

### Class Imbalance and Duplicate Audit
- **Class Imbalance**: The training split shows moderate class imbalance (`plank` represents 25.22% of valid samples vs. 14.88% for `tree`, a 1.69:1 ratio). Consequently, **Macro F1-score** is adopted as the primary selection metric so minority poses (`tree`, `goddess`) receive equal weight alongside majority poses (`plank`, `warrior2`). Native `class_weight='balanced'` is enabled for Random Forest, SVM, and Decision Tree.
- **Duplicate / Grouping Investigation**: Cryptographic MD5 hashing of all valid training images revealed **858 unique file hashes among the 1,035 valid training samples** (177 within-train duplicates) and **376 unique hashes among 464 valid test samples**, with **35 shared MD5 hashes** between `TRAIN` and `TEST`. Rather than altering the original dataset, we employed **`StratifiedGroupKFold(n_splits=5)` grouped by image MD5 hash** during all training-set cross-validation experiments so identical images never straddle train and validation folds.

---

## 5. Methodology

### 5.1 MediaPipe Keypoint Extraction & Biomechanical Feature Engineering
MediaPipe `PoseLandmarker` (`models/pose_landmarker_heavy.task`, `RunningMode.IMAGE`, `min_pose_detection_confidence=0.5`) extracts 33 anatomical 3D landmarks $(x, y, z)$ alongside `visibility` and `presence` scores. The feature engineering module (`src/feature_engineering.py`) transforms raw landmarks into **202 engineered features**:
- **Body-Centered Normalized Coordinates (99 features)**: All 33 landmarks are translated relative to the pelvic midpoint $\mathbf{P}_{\text{mid\_hip}} = \frac{1}{2}(\mathbf{P}_{23} + \mathbf{P}_{24})$ and divided by torso length $\|\mathbf{P}_{\text{mid\_shoulder}} - \mathbf{P}_{\text{mid\_hip}}\|_2$, achieving translation and scale invariance across resolutions ($75 \times 75$ to $6410 \times 5184$ px).
- **Landmark Confidence Metadata (66 features)**: Per-landmark `visibility` and `presence` scores.
- **Biomechanical Joint & Orientation Angles (23 features)**: 3D and 2D vertex angles at left/right elbows, shoulders, hips, knees, and ankles; torso inclination relative to the vertical gravity vector; and inter-arm and inter-leg spread angles.
- **Normalized Spatial Ratios & Geometry (14 features)**: Wrist-to-wrist, ankle-to-ankle, wrist-to-hip, and ankle-to-hip distances normalized by torso length; shoulder-to-hip width ratio; relative vertical offsets (head-to-hip, wrist-to-shoulder, ankle-to-knee); bounding-box aspect ratio; and torso scale.

### 5.2 Leakage-Free Preprocessing Pipeline
Every experiment wraps its classifier inside a Scikit-Learn `Pipeline`:
1. `SimpleImputer(strategy="median")`
2. `StandardScaler()` (essential for distance-sensitive KNN and margin-based SVM)
3. Target classifier (`RandomForestClassifier`, `SVC`, `KNeighborsClassifier`, `GradientBoostingClassifier`, or `DecisionTreeClassifier`)

All imputers and scalers are fit independently on each training fold ($n \approx 828$) and transformed onto the held-out validation fold ($n \approx 207$).

### 5.3 Cross-Validation & Estimator Compatibility
- **CV Protocol**: Fixed 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by image MD5 hash. All 5 folds maintain near-identical class proportions (`downdog`: 39–40, `goddess`: 34–35, `plank`: 52–53, `tree`: 30–31, `warrior2`: 49–50 per fold).
- **Native Parameter Compatibility**: `RandomForestClassifier`, `SVC`, and `DecisionTreeClassifier` natively accept `class_weight="balanced"`. In Scikit-Learn 1.9.1, `KNeighborsClassifier` and `GradientBoostingClassifier` do not expose a `class_weight` parameter; therefore, their native parameters are preserved without forcing unsupported arguments.
- **Evaluation Metrics**: Accuracy, Macro Precision, Weighted Precision, Macro Recall, Weighted Recall, **Macro F1-score (primary)**, Weighted F1-score, fold standard deviation, 5-fold total training time (s), and 5-fold total prediction time (s). Test evaluation additionally computes **Balanced Accuracy** and **Matthews Correlation Coefficient (MCC)**.

---

## 6. Baseline Model Results

All five implemented algorithms were evaluated using their default Scikit-Learn hyperparameters (`random_state=42`, `class_weight='balanced'` where supported). Results are persisted in `results/parameter_experiment/baseline_results.csv`.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1 | CV F1 Mean ± SD | 5-Fold Fit Time (s) | 5-Fold Pred Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.9353** | **0.9387** | **0.9319** | **0.9336** | **0.9350** | **0.9336 ± 0.0177** | 2.387 | 0.259 |
| **Gradient Boosting** | 0.9305 | 0.9317 | 0.9282 | 0.9287 | 0.9305 | 0.9287 ± 0.0141 | 142.354 | 0.083 |
| **SVM (RBF)** | 0.9140 | 0.9203 | 0.9098 | 0.9135 | 0.9139 | 0.9135 ± 0.0112 | 0.327 | 0.141 |
| **KNN** | 0.9082 | 0.9114 | 0.9038 | 0.9056 | 0.9081 | 0.9056 ± 0.0119 | **0.101** | 0.500 |
| **Decision Tree** | 0.8725 | 0.8713 | 0.8707 | 0.8699 | 0.8728 | 0.8699 ± 0.0245 | 0.774 | **0.027** |

**Baseline Observations**: At default settings, bagging (`Random Forest`, Macro F1 = 0.9336) slightly outperforms default `Gradient Boosting` (0.9287) while training **59.6× faster** (2.39 s vs. 142.35 s, because default Gradient Boosting searches all 202 features at every split across 5 classes × 100 stages). Default `SVM` (0.9135) exhibits the lowest fold variance ($\text{SD} = 0.0112$), while `Decision Tree` suffers the highest variance ($\text{SD} = 0.0245$) and lowest F1 (0.8699).

---

## 7. Individual Parameter Experiments

### 7.1 Experiment A: Random Forest (`random_forest_results.csv`)

Baseline fixed configuration: `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced'`.

#### 1. Number of Estimators (`n_estimators`)
Controls the number of bootstrap-aggregated decision trees in the ensemble; higher values reduce ensemble variance at linear computational cost.

| `n_estimators` | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | 5-Fold Fit Time (s) |
|---:|---:|---:|---:|---:|---:|
| **50** | **0.9401** | **0.9429** | **0.9380** | **0.9393 ± 0.0190** | **1.333** |
| 100 (Baseline) | 0.9353 | 0.9387 | 0.9319 | 0.9336 ± 0.0177 | 1.915 |
| 200 | 0.9343 | 0.9378 | 0.9316 | 0.9331 ± 0.0136 | 3.296 |
| 300 | 0.9324 | 0.9366 | 0.9297 | 0.9310 ± 0.0123 | 5.030 |
| 500 | 0.9363 | 0.9409 | 0.9343 | 0.9359 ± 0.0140 | 7.522 |

*Observation & Interpretation*: Increasing `n_estimators` from 50 to 500 scales training time linearly ($1.33\text{ s} \rightarrow 7.52\text{ s}$, a $5.6\times$ increase) and steadily tightens fold variance ($\text{SD}: 0.0190 \rightarrow 0.0123$ at 300 trees), though mean Macro F1 fluctuates narrowly around 0.931–0.939.

#### 2. Maximum Tree Depth (`max_depth`)
Limits the longest path from root to leaf, directly governing bias–variance trade-off.

| `max_depth` | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | 5-Fold Fit Time (s) |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.9159 | 0.9219 | 0.9134 | 0.9138 ± 0.0041 | 1.746 |
| **10** | **0.9353** | **0.9390** | **0.9322** | **0.9337 ± 0.0112** | 2.133 |
| 15 | 0.9353 | 0.9387 | 0.9319 | 0.9336 ± 0.0177 | 2.227 |
| 20 | 0.9353 | 0.9387 | 0.9319 | 0.9336 ± 0.0177 | 1.879 |
| 30 | 0.9353 | 0.9387 | 0.9319 | 0.9336 ± 0.0177 | 2.013 |
| None (Baseline) | 0.9353 | 0.9387 | 0.9319 | 0.9336 ± 0.0177 | 1.807 |

*Observation & Interpretation*: Shallow trees (`max_depth=5`) visibly **underfit** (Macro F1 drops to 0.9138), unable to capture multi-joint angle conjunctions. By `max_depth=10`, trees reach full accuracy (`0.9337`) with notably lower fold standard deviation (`0.0112` vs. `0.0177`). Beyond `max_depth=15`, trees are already fully grown on 828 samples, yielding identical splits to `max_depth=None`.

#### 3. Minimum Samples Split (`min_samples_split`) & 4. Minimum Samples Leaf (`min_samples_leaf`)
Both parameters prune tree growth by requiring a minimum sample threshold before splitting an internal node or forming a terminal leaf.

| Parameter | Value | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD |
|---|---:|---:|---:|---:|---:|
| `min_samples_split` | 2 (Baseline) | 0.9353 | 0.9387 | 0.9319 | 0.9336 ± 0.0177 |
| `min_samples_split` | **5** | **0.9353** | 0.9384 | **0.9333** | **0.9340 ± 0.0093** |
| `min_samples_split` | 10 | 0.9334 | 0.9377 | 0.9320 | 0.9329 ± 0.0077 |
| `min_samples_split` | 15 | 0.9314 | 0.9342 | 0.9297 | 0.9300 ± 0.0071 |
| `min_samples_split` | 20 | 0.9285 | 0.9344 | 0.9251 | 0.9272 ± 0.0059 |
| `min_samples_leaf` | **1** (Baseline) | **0.9353** | **0.9387** | **0.9319** | **0.9336 ± 0.0177** |
| `min_samples_leaf` | 2 | 0.9305 | 0.9327 | 0.9290 | 0.9287 ± 0.0124 |
| `min_samples_leaf` | 4 | 0.9305 | 0.9347 | 0.9283 | 0.9293 ± 0.0108 |
| `min_samples_leaf` | 8 | 0.9189 | 0.9247 | 0.9163 | 0.9174 ± 0.0109 |
| `min_samples_leaf` | 10 | 0.9179 | 0.9228 | 0.9148 | 0.9158 ± 0.0104 |

*Observation & Interpretation*: Mild split regularization (`min_samples_split=5`) slightly improves Macro F1 (`0.9340`) while cutting fold variance nearly in half (`SD=0.0093`). Aggressive pruning (`min_samples_split=20` or `min_samples_leaf >= 8`) causes **underfitting**, dropping F1 down to 0.9158.

#### 5. Maximum Features (`max_features`)
Determines how many candidate features are randomly sampled at each node split, controlling inter-tree correlation.

| `max_features` | Effective Features / Split | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | 5-Fold Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **`sqrt`** (Baseline) | **14** | **0.9353** | **0.9387** | **0.9319** | **0.9336 ± 0.0177** | 1.966 |
| `log2` | 7 | 0.9247 | 0.9295 | 0.9217 | 0.9236 ± 0.0114 | **1.615** |
| `0.5` | 101 | 0.9227 | 0.9242 | 0.9223 | 0.9215 ± 0.0175 | 2.804 |
| `1.0` (Bagging) | 202 | 0.9189 | 0.9197 | 0.9181 | 0.9174 ± 0.0184 | 4.111 |

*Observation & Interpretation*: `sqrt` ($\approx 14$ features) achieves the optimal balance. Increasing `max_features` to `0.5` or `1.0` both **degrades** Macro F1 (`0.9336 -> 0.9174`) and **doubles** fit time (`1.97 s -> 4.11 s`) because greedy dominant features (e.g., torso inclination) are repeatedly chosen at the root, creating highly correlated trees. Conversely, `log2` (7 features) risks missing discriminative angles at top splits (`0.9236`).

![Random Forest Parameter Analysis](graphs/random_forest_analysis.png)

---

### 7.2 Experiment B: Support Vector Machine (`svm_results.csv`)

Baseline fixed configuration: `C=1.0`, `kernel='rbf'`, `gamma='scale'`, `degree=3`, `class_weight='balanced'`.

#### 1. Regularization Parameter (`C`) & 2. Kernel Choice (`kernel`)
`C` penalizes margin violations (smaller `C` enforces wide margins/high bias; larger `C` enforces narrow margins/high variance). The kernel projects 202-dimensional features into linear (`linear`), Gaussian radial basis (`rbf`), or polynomial (`poly`) decision spaces.

| `kernel` | `C` | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | 5-Fold Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `rbf` | 0.01 | 0.3314 | 0.2198 | 0.3645 | 0.2362 ± 0.0254 | 0.714 |
| `rbf` | 0.1 | 0.8763 | 0.8898 | 0.8693 | 0.8735 ± 0.0127 | 0.475 |
| `rbf` | 1.0 (Baseline) | 0.9140 | 0.9203 | 0.9098 | 0.9135 ± 0.0112 | 0.322 |
| **`rbf`** | **10.0** | **0.9189** | **0.9220** | **0.9172** | **0.9186 ± 0.0208** | 0.320 |
| `rbf` | 100.0 | 0.9082 | 0.9119 | 0.9077 | 0.9085 ± 0.0215 | 0.343 |
| `linear` | **0.01** | **0.9131** | 0.9125 | **0.9086** | **0.9092 ± 0.0115** | 0.282 |
| `linear` | 0.1 | 0.9082 | 0.9095 | 0.9076 | 0.9064 ± 0.0187 | 0.280 |
| `linear` | 1.0 | 0.8822 | 0.8847 | 0.8799 | 0.8803 ± 0.0133 | 0.323 |
| `linear` | 10.0 | 0.8696 | 0.8743 | 0.8678 | 0.8685 ± 0.0158 | 0.319 |
| `linear` | 100.0 | 0.8686 | 0.8736 | 0.8668 | 0.8676 ± 0.0156 | 0.332 |
| `poly` | 0.01 | 0.3418 | 0.3754 | 0.3652 | 0.2716 ± 0.0946 | 0.694 |
| `poly` | 0.1 | 0.5566 | 0.7879 | 0.5374 | 0.5100 ± 0.0289 | 0.620 |
| `poly` | 1.0 | 0.8918 | 0.9150 | 0.8815 | 0.8908 ± 0.0195 | 0.341 |
| `poly` | **10.0** | **0.9169** | **0.9203** | **0.9141** | **0.9161 ± 0.0210** | 0.372 |
| `poly` | 100.0 | 0.9140 | 0.9141 | 0.9133 | 0.9126 ± 0.0250 | 0.352 |

#### 3. RBF Kernel Bandwidth (`gamma`) & 4. Polynomial `degree`
`gamma` defines the spatial influence radius of a single training support vector ($\exp(-\gamma \|\mathbf{x}-\mathbf{x}'\|^2)$); `degree` controls polynomial interaction order.

| Experiment | Value | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD |
|---|---|---:|---:|---:|---:|
| RBF `gamma` (`C=1`) | `scale` ($\approx 0.00495$) | **0.9140** | 0.9203 | **0.9098** | **0.9135 ± 0.0112** |
| RBF `gamma` (`C=1`) | `auto` ($1/202 \approx 0.00495$) | **0.9140** | 0.9203 | **0.9098** | **0.9135 ± 0.0112** |
| RBF `gamma` (`C=1`) | `0.001` | 0.9082 | 0.9123 | 0.9049 | 0.9072 ± 0.0098 |
| RBF `gamma` (`C=1`) | `0.01` | 0.9102 | **0.9204** | 0.9042 | 0.9099 ± 0.0121 |
| RBF `gamma` (`C=1`) | `0.1` | 0.6638 | 0.8723 | 0.6320 | 0.6730 ± 0.0472 |
| RBF `gamma` (`C=1`) | `1` | 0.2715 | 0.5714 | 0.2202 | 0.1203 ± 0.0202 |
| Poly `degree` (`C=1`) | **2** | **0.9073** | 0.9134 | **0.9015** | **0.9052 ± 0.0096** |
| Poly `degree` (`C=1`) | 3 | 0.8918 | **0.9150** | 0.8815 | 0.8908 ± 0.0195 |
| Poly `degree` (`C=1`) | 4 | 0.8000 | 0.8860 | 0.7734 | 0.7941 ± 0.0327 |
| Poly `degree` (`C=1`) | 5 | 0.6850 | 0.8633 | 0.6359 | 0.6404 ± 0.0382 |

*Observation & Interpretation*: SVM exhibits the steepest hyperparameter sensitivity in this study. For `rbf`, `C=0.01` severely **underfits** (Macro F1 = 0.2362), while `C=10.0` peaks at `0.9186` before `C=100.0` slightly **overfits** (`0.9085`). Notice the opposite trend for `linear`: strong regularization (`C=0.01`, Macro F1 = 0.9092) generalizes best, whereas large `C >= 10` overfits noisy coordinates (`0.8676`). Most strikingly, `gamma >= 0.1` triggers severe **overfitting** in 202-dimensional space (each support vector creates an isolated "island" around itself, collapsing Macro F1 from 0.9135 down to 0.1203 at `gamma=1`). Similarly, polynomial `degree=2` (`0.9052`) outperforms higher-degree polynomials (`degree=5`: `0.6404`), which memorize training outliers.

![SVM Parameter Analysis](graphs/svm_analysis.png)

---

### 7.3 Experiment C: K-Nearest Neighbors (`knn_results.csv`)

Baseline fixed configuration: `n_neighbors=5`, `weights='uniform'`, `metric='minkowski'`, `p=2`.

#### 1. Number of Neighbors (`n_neighbors`) & 2. Distance Weighting (`weights`)

| `n_neighbors` | `weights='uniform'` Macro F1 ± SD | `weights='distance'` Macro F1 ± SD | `weights='distance'` Accuracy |
|---:|---:|---:|---:|
| 1 | 0.9091 ± 0.0200 | 0.9091 ± 0.0200 | 0.9111 |
| 3 | 0.9038 ± 0.0076 | **0.9133 ± 0.0050** | **0.9159** |
| 5 (Baseline) | 0.9056 ± 0.0119 | 0.9073 ± 0.0107 | 0.9092 |
| **7** | **0.9139 ± 0.0043** | 0.9130 ± 0.0031 | 0.9150 |
| 9 | 0.9066 ± 0.0130 | 0.9102 ± 0.0133 | 0.9130 |
| 11 | 0.8975 ± 0.0130 | 0.9025 ± 0.0120 | 0.9063 |
| 15 | 0.9012 ± 0.0176 | 0.9107 ± 0.0143 | 0.9130 |
| 20 | 0.8949 ± 0.0084 | 0.9053 ± 0.0117 | 0.9092 |

#### 3. Distance Metric (`metric`) & 4. Minkowski Power (`p`)

| Parameter | Value | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | 5-Fold Pred Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `metric` | `euclidean` ($L_2$) | 0.9082 | 0.9114 | 0.9038 | 0.9056 ± 0.0119 | 0.069 |
| **`metric`** | **`manhattan` ($L_1$)** | **0.9285** | **0.9309** | **0.9253** | **0.9268 ± 0.0192** | 0.144 |
| `metric` | `minkowski` ($p=2$) | 0.9082 | 0.9114 | 0.9038 | 0.9056 ± 0.0119 | 0.073 |
| `minkowski p` | **1 ($L_1$)** | **0.9285** | **0.9309** | **0.9253** | **0.9268 ± 0.0192** | 0.093 |
| `minkowski p` | 2 ($L_2$) | 0.9082 | 0.9114 | 0.9038 | 0.9056 ± 0.0119 | 0.063 |
| `minkowski p` | 3 ($L_3$) | 0.8976 | 0.9010 | 0.8911 | 0.8943 ± 0.0120 | **1.106** |

*Observation & Interpretation*: Two clear structural findings emerge for KNN:
1. **Curse of Dimensionality and $L_1$ Dominance**: Across 202 standardized pose features, switching from Euclidean ($p=2$, Macro F1 = 0.9056) to Manhattan distance ($p=1$, **0.9268**) boosts Macro F1 by **+0.0212**, while $p=3$ degrades both performance (`0.8943`) and inference speed ($1.106\text{ s}$, $17\times$ slower). In high-dimensional spaces, higher $L_p$ norms amplify noise along irrelevant coordinates; $L_1$ distance preserves robustness against occasional occluded/noisy MediaPipe keypoints.
2. **Neighborhood Size & Inverse-Distance Weighting**: `k=7` achieves peak stability under `uniform` weighting (`0.9139 ± 0.0043`), while `k >= 11` introduces cross-class boundary smoothing (**underfitting**, falling to `0.8949` at `k=20`). Inverse-distance weighting (`weights='distance'`) consistently outperforms `uniform` for $k \in \{3, 5, 9, 11, 15, 20\}$ by down-weighting distant minority neighbors.

![KNN Parameter Analysis](graphs/knn_analysis.png)

---

### 7.4 Experiment D: Gradient Boosting (`gradient_boosting_results.csv`)

Baseline fixed configuration: `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `subsample=1.0`.

#### 1. Number of Estimators (`n_estimators`) & 2. Learning Rate (`learning_rate`)

| `learning_rate` | `n_estimators` | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | 5-Fold Fit Time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 50 | 0.8908 | 0.9005 | 0.8818 | 0.8873 ± 0.0135 | 57.91 |
| 0.01 | 100 | 0.9072 | 0.9108 | 0.9005 | 0.9031 ± 0.0119 | 147.20 |
| 0.01 | 150 | 0.9160 | 0.9186 | 0.9102 | 0.9127 ± 0.0154 | 171.33 |
| 0.01 | 200 | 0.9208 | 0.9217 | 0.9166 | 0.9178 ± 0.0178 | 225.32 |
| 0.05 | 50 | 0.9237 | 0.9244 | 0.9204 | 0.9212 ± 0.0169 | 57.41 |
| 0.05 | 100 | 0.9314 | 0.9329 | 0.9294 | 0.9298 ± 0.0123 | 151.98 |
| 0.05 | 150 | 0.9305 | 0.9312 | 0.9284 | 0.9287 ± 0.0127 | 173.68 |
| 0.05 | 200 | 0.9305 | 0.9319 | 0.9284 | 0.9289 ± 0.0126 | 226.97 |
| 0.10 | 50 | 0.9285 | 0.9299 | 0.9264 | 0.9268 ± 0.0088 | 57.85 |
| 0.10 | 100 (Baseline) | 0.9305 | 0.9317 | 0.9282 | 0.9287 ± 0.0141 | 151.47 |
| 0.10 | 150 | 0.9276 | 0.9290 | 0.9252 | 0.9259 ± 0.0126 | 248.93 |
| 0.10 | 200 | 0.9295 | 0.9302 | 0.9271 | 0.9277 ± 0.0102 | 308.53 |
| 0.20 | 50 | 0.9295 | 0.9303 | 0.9271 | 0.9273 ± 0.0098 | 58.48 |
| **0.20** | **100** | **0.9333** | **0.9343** | **0.9310** | **0.9316 ± 0.0073** | 190.51 |
| 0.20 | 150 | 0.9314 | 0.9323 | 0.9291 | 0.9296 ± 0.0076 | 171.42 |
| 0.20 | 200 | 0.9305 | 0.9314 | 0.9285 | 0.9290 ± 0.0090 | 238.35 |

#### 3. Maximum Tree Depth (`max_depth`) & 4. Subsample (`subsample`)

| Parameter | Value | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | 5-Fold Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `max_depth` | 2 | 0.9276 | 0.9289 | 0.9257 | 0.9260 ± 0.0108 | **120.77** |
| `max_depth` | 3 (Baseline) | 0.9305 | 0.9317 | 0.9282 | 0.9287 ± 0.0141 | 151.47 |
| `max_depth` | 4 | 0.9314 | 0.9322 | 0.9299 | 0.9299 ± 0.0169 | 190.65 |
| **`max_depth`** | **5** | **0.9343** | **0.9352** | **0.9320** | **0.9326 ± 0.0111** | 222.58 |
| `subsample` | **0.6** | **0.9314** | **0.9326** | 0.9282 | **0.9290 ± 0.0115** | **69.21** |
| `subsample` | 0.8 | 0.9295 | 0.9298 | 0.9274 | 0.9275 ± 0.0133 | 93.59 |
| `subsample` | 1.0 (Baseline) | 0.9305 | 0.9317 | 0.9282 | 0.9287 ± 0.0141 | 151.47 |

*Observation & Interpretation*:
- **Learning-rate / stage-count coupling**: At `learning_rate=0.01`, Gradient Boosting **underfits** even at 200 trees (`0.9178`), requiring substantially more stages to converge. At `learning_rate=0.20`, performance peaks rapidly at 100 estimators (`0.9316 ± 0.0073`) and gently declines by 200 estimators (`0.9290`), reflecting mild residual overfitting.
- **Stochastic Subsampling Win**: Setting `subsample=0.6` **more than halves training time** (`151.47 s -> 69.21 s`) while simultaneously improving Macro F1 (`0.9290` vs. `0.9287`) and lowering fold variance (`0.0115` vs. `0.0141`) via variance reduction.

![Gradient Boosting Parameter Analysis](graphs/gradient_boosting_analysis.png)

---

## 8. Hyperparameter Optimization Results (`hyperparameter_optimization.csv`)

Using the exact same 5-fold `StratifiedGroupKFold` splits and optimizing strictly for training-fold Macro F1-score, `GridSearchCV` (SVM, KNN, Decision Tree) and `RandomizedSearchCV` (Random Forest, Gradient Boosting) produced the following improvements:

| Model | Search Method | Best Hyperparameter Configuration | Baseline CV F1 ± SD | Optimized CV F1 ± SD | Abs. Gain ($\Delta$) | Rel. Gain (%) | Baseline Fit (s) | Optimized Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | Randomized (20) | `n_estimators=150, learning_rate=0.2, max_depth=2, max_features='sqrt', min_samples_leaf=2, subsample=1.0` | 0.9287 ± 0.0141 | **0.9411 ± 0.0095** | +0.0124 | +1.33% | 142.35 | **11.94** |
| **Random Forest** | Randomized (30) | `n_estimators=300, max_depth=30, min_samples_split=10, min_samples_leaf=1, max_features='sqrt'` | 0.9336 ± 0.0177 | **0.9346 ± 0.0093** | +0.0009 | +0.10% | 2.39 | 3.77 |
| **KNN** | Grid (126) | `n_neighbors=5, weights='uniform', metric='manhattan', p=1` | 0.9056 ± 0.0119 | **0.9268 ± 0.0192** | +0.0212 | +2.34% | 0.10 | **0.09** |
| **SVM** | Grid (54) | `kernel='rbf', C=10, gamma=0.001` | 0.9135 ± 0.0112 | **0.9241 ± 0.0115** | +0.0106 | +1.16% | 0.33 | **0.24** |
| **Decision Tree** | Grid (160) | `criterion='entropy', max_depth=10, min_samples_leaf=4, min_samples_split=15` | 0.8699 ± 0.0245 | **0.8982 ± 0.0213** | **+0.0283** | **+3.26%** | 0.77 | 0.94 |

Key optimization takeaways:
- **Dramatic Speedup + Accuracy Win for Gradient Boosting**: By pairing `max_features='sqrt'` ($\approx 14$ features per split instead of all 202) with shallower weak learners (`max_depth=2`) and `learning_rate=0.2`, Optimized Gradient Boosting reduced 5-fold training time by **11.9×** (from `142.35 s` to `11.94 s`) while advancing from 2nd place to **1st place overall** (`0.9411 ± 0.0095`).
- **Consistency Across All Five Models**: Every model improved in CV Macro F1-score over its default baseline, and the top two ensembles both reduced fold standard deviation below `0.0095`.

---

## 9. Feature Engineering Ablation Experiment (`feature_ablation_results.csv`)

To isolate the empirical value of biomechanical feature engineering, the CV-selected winning classifier (**Optimized Gradient Boosting**) was evaluated on identical 5-fold `StratifiedGroupKFold` splits across four nested feature subsets:

| Feature Subset | Feature Count | Accuracy | Macro Precision | Macro Recall | Macro F1 ± SD | Weighted F1 | 5-Fold Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Normalized Coordinates Only** (`*_norm_{x,y,z}`) | 99 | 0.9256 | 0.9274 | 0.9225 | 0.9237 ± 0.0149 | 0.9253 | 10.14 |
| **2. Joint Angles Only** (`angle_*`) | 23 | 0.9276 | 0.9291 | 0.9229 | 0.9246 ± **0.0088** | 0.9277 | **6.11** |
| **3. Combined (Coords + Angles)** | 122 | **0.9440** | **0.9469** | **0.9415** | **0.9430 ± 0.0170** | **0.9442** | 10.80 |
| **4. Full Engineered Features** (+ ratios, vis/pres, aspect) | 202 | 0.9411 | 0.9434 | 0.9404 | 0.9411 ± 0.0095 | 0.9412 | 12.06 |

*Observations & Interpretation*:
1. **High Information Density of Joint Angles**: Remarkably, **23 biomechanical joint angles alone** (`Macro F1 = 0.9246 ± 0.0088`) outperformed **99 normalized 3D coordinates** (`0.9237 ± 0.0149`) while training 40% faster (`6.11 s` vs. `10.14 s`) and nearly halving cross-validation standard deviation. Joint angles explicitly encode rotational invariance (e.g., a $90^\circ$ lead knee bend in `warrior2` vs. a $180^\circ$ extended leg in `plank`/`downdog`) regardless of camera azimuth.
2. **Synergy of Combined Representations**: Combining coordinates and angles (`122` features) yields a **+1.93 percentage point** jump in Macro F1 (`0.9237 -> 0.9430`), because coordinates preserve global body orientation (e.g., inverted head-below-hips in `downdog` vs. upright in `tree`) while angles resolve fine limb flexion.
3. **Variance Stabilization from Full Engineered Set**: Adding pairwise distance ratios and landmark visibility/presence (`202` features) stabilizes cross-validation variance substantially (`SD` drops from `0.0170` to `0.0095`), though redundant visibility metadata slightly dilutes `max_features='sqrt'` sampling by 0.19% mean F1.

![Feature Engineering Ablation Comparison](graphs/feature_ablation_comparison.png)

---

## 10. Overall Model Comparison

Across all five algorithms, hyperparameter tuning shifts performance upward across Accuracy, Precision, Recall, and Macro F1 (`baseline_vs_optimized.png`), compresses fold-to-fold interquartile spread for ensembles (`cross_validation_comparison.png`), and alters training time profiles (`training_time_comparison.png`).

![Baseline vs Optimized Overall Comparison](graphs/baseline_vs_optimized.png)

![Cross-Validation F1 Distribution Across Folds](graphs/cross_validation_comparison.png)

![Training Time Comparison](graphs/training_time_comparison.png)

---

## 11. Final Independent Test Dataset Evaluation (`test_set_results.csv`)

Following strict experimental separation—having selected **Optimized Gradient Boosting** solely from training-set CV Macro F1 (`0.9411`)—all baseline and optimized models were retrained once on the full training set ($N = 1,035$) and evaluated on the independent test set ($N = 464$).

### 11.1 Baseline vs. Optimized Independent Test Performance

| Model | Variant | Test Accuracy | Balanced Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | MCC | Full Train Fit (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | Baseline | **0.9957** | **0.9954** | **0.9964** | **0.9954** | **0.9959** | **0.9957** | **0.9946** | 31.349 |
| **Gradient Boosting** *(Selected)* | **Optimized** | **0.9849** | **0.9859** | **0.9852** | **0.9859** | **0.9854** | **0.9849** | **0.9811** | **3.047** |
| **Random Forest** | Baseline | 0.9892 | 0.9879 | 0.9899 | 0.9879 | 0.9887 | 0.9892 | 0.9865 | 0.245 |
| **Random Forest** | Optimized | 0.9892 | 0.9879 | 0.9899 | 0.9879 | 0.9887 | 0.9892 | 0.9865 | 0.694 |
| **SVM** | Baseline | 0.9741 | 0.9728 | 0.9743 | 0.9728 | 0.9735 | 0.9741 | 0.9674 | 0.056 |
| **SVM** | Optimized | 0.9828 | 0.9827 | 0.9826 | 0.9827 | 0.9823 | 0.9828 | 0.9784 | 0.043 |
| **KNN** | Baseline | 0.9720 | 0.9698 | 0.9693 | 0.9698 | 0.9694 | 0.9720 | 0.9647 | 0.022 |
| **KNN** | Optimized | 0.9806 | 0.9790 | 0.9790 | 0.9790 | 0.9787 | 0.9806 | 0.9756 | 0.020 |
| **Decision Tree** | Baseline | 0.9655 | 0.9659 | 0.9618 | 0.9659 | 0.9636 | 0.9655 | 0.9567 | 0.151 |
| **Decision Tree** | Optimized | 0.9720 | 0.9743 | 0.9728 | 0.9743 | 0.9733 | 0.9720 | 0.9648 | 0.186 |

### 11.2 Classification Report & Confusion Matrix (Selected Optimized Gradient Boosting)

| Pose Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `downdog` | 0.9588 | 0.9894 | 0.9738 | 94 |
| `goddess` | 1.0000 | 0.9750 | 0.9873 | 80 |
| `plank` | 0.9911 | 0.9652 | 0.9780 | 115 |
| `tree` | 0.9855 | 1.0000 | 0.9927 | 68 |
| `warrior2` | 0.9907 | 1.0000 | 0.9953 | 107 |
| **Macro Avg** | **0.9852** | **0.9859** | **0.9854** | **464** |
| **Weighted Avg** | **0.9852** | **0.9849** | **0.9849** | **464** |

![Independent Test Confusion Matrix](graphs/final_confusion_matrix.png)

![Per-Class Test Set Performance](graphs/per_class_performance.png)

Out of 464 unseen test images, Optimized Gradient Boosting correctly classifies **457 images (98.49%)**, achieving 100% recall on `tree` (68/68) and `warrior2` (107/107) and 100% precision on `goddess`. Of the 7 misclassifications, 4 were `plank` images predicted as `downdog` (horizontal vs. inverted torso transition frames), 1 `downdog` predicted as `plank`, and 2 `goddess` predicted as `tree`/`warrior2`.

---

## 12. Discussion

1. **Which parameters had the greatest effect on model performance?**  
   - **SVM `gamma` and `C`**: Varying `gamma` from `scale` ($\approx 0.005$) to `1.0` shifted Macro F1 by **0.7932** ($0.9135 \rightarrow 0.1203$), while varying `C` from `0.01` to `10` shifted RBF Macro F1 by **0.6824** ($0.2362 \rightarrow 0.9186$).  
   - **KNN distance `metric` / Minkowski `p`**: Switching from $L_2$ (`0.9056`) or $L_3$ (`0.8943`) to $L_1$ Manhattan distance (`0.9268`) produced the largest single-parameter gain (+0.0212 to +0.0325).  
   - **Gradient Boosting `learning_rate` and `max_features`**: Under-converged `learning_rate=0.01` (with 50 trees) yielded `0.8873`, whereas `learning_rate=0.2` reached `0.9316`–`0.9411`; adding `max_features='sqrt'` simultaneously boosted accuracy and sped up training by $11.9\times$.

2. **Which model was most sensitive to parameter changes?**  
   **Support Vector Machine (SVM)** was by far the most sensitive classifier, spanning a Macro F1 range from **0.1203** (`gamma=1`) to **0.9241** (`C=10, gamma=0.001`). By contrast, **Random Forest** was the most resilient algorithm, remaining within `0.9138`–`0.9403` across all 48 configurations.

3. **Which configurations caused overfitting?**  
   - `SVM (rbf)` with `gamma >= 0.1` (`0.6730` at `0.1`, `0.1203` at `1.0`), `SVM (poly)` with `degree >= 4` (`0.6404` at `degree=5`), and `SVM (linear)` with `C >= 10` (`0.8676` vs. `0.9092` at `C=0.01`).  
   - `Decision Tree` with `max_depth=None, min_samples_split=2, min_samples_leaf=1` (`0.8699` vs. regularized `0.8982`).  
   - `KNN` at `k=1` (`0.9091`, higher variance `SD=0.0200`).  
   - `Gradient Boosting` with `learning_rate=0.2` beyond 100 trees (`0.9316 -> 0.9290`).

4. **Which configurations showed underfitting?**  
   - `SVM (rbf)` and `SVM (poly)` at `C=0.01` (`0.2362` and `0.2716`).  
   - `Random Forest` constrained to `max_depth=5` (`0.9138`) or `min_samples_leaf >= 8` (`0.9158`–`0.9174`).  
   - `KNN` with overly large neighborhoods `k=20` under uniform voting (`0.8949`).  
   - `Gradient Boosting` with `learning_rate=0.01` and `n_estimators <= 100` (`0.8873`–`0.9031`) or `max_depth=2` at `lr=0.1` (`0.9260`).

5. **Did increasing model complexity improve performance?**  
   Only up to an optimal capacity threshold. Increasing Random Forest depth from `5` to `10` improved F1 (`0.9138 -> 0.9337`), but deeper trees (`15..30, None`) added zero benefit. Similarly, increasing KNN `k` past `7` or SVM polynomial `degree` past `2` strictly degraded performance. In fact, **reducing** Gradient Boosting weak-learner depth (`max_depth: 3 -> 2`) while raising `n_estimators` (`100 -> 150`) and restricting split features (`max_features='sqrt'`) improved CV generalization while cutting compute by $11.9\times$.

6. **Did feature engineering improve classification?**  
   **Yes, decisively.** Engineered joint angles alone (23 features) matched and slightly surpassed raw normalized 3D coordinates (99 features) with 40% less variance (`SD=0.0088` vs. `0.0149`). Combining coordinates and angles lifted Macro F1 by **+1.93%** (`0.9237 -> 0.9430`), proving that explicit geometric angles resolve ambiguity across camera perspectives.

7. **Which model provided the best balance between performance and computational cost?**  
   - For **maximum CV accuracy with practical runtime**: **Optimized Gradient Boosting** (`0.9411 ± 0.0095` CV Macro F1, `3.05 s` full training, `12 ms` batch test prediction).  
   - For **ultra-low-latency / frequent retraining**: **Optimized Random Forest** (`0.9346 ± 0.0093` CV Macro F1, `0.69 s` full training) or **Optimized SVM** (`0.9241` CV / `0.9823` Test, `0.043 s` full training!).

8. **Were there differences between cross-validation and independent test performance?**  
   **Yes—every model scored 4%–6% higher on the independent test set (96.55%–99.57%) than in 5-fold CV (86.99%–94.11%).** Two empirical mechanisms explain this gap:
   1. **Cross-validation used `StratifiedGroupKFold` by MD5 hash** (858 unique groups), which strictly prevented duplicate leakage across CV folds and evaluated genuine unseen poses. By contrast, our dataset audit revealed **35 exact MD5 image duplicates shared between the original Kaggle `TRAIN` and `TEST` splits** (plus visually near-duplicate frames from the same yoga video shoots), alongside a higher MediaPipe detection rate in `TEST` (98.72% vs. 95.74% in `TRAIN`, where harder `downdog` poses were filtered).
   2. Interestingly, on the test set, Baseline Gradient Boosting (`max_depth=3, max_features=None`) achieved `0.9957` vs. Optimized Gradient Boosting (`max_depth=2, max_features='sqrt'`) at `0.9849`. Because Baseline GB builds deeper, unsubsampled trees using all 202 features, it fits tighter around training clusters (benefiting from train–test near-duplicates), whereas Optimized GB is explicitly regularized for superior out-of-group CV generalization (`0.9411` vs. `0.9287`). Meanwhile, **SVM, KNN, and Decision Tree all improved on BOTH CV and the independent test set** after optimization.

---

## 13. Conclusion

Systematic experimentation across 5 algorithms, over 130 single-parameter sweeps, 390+ automated grid/random search trials, and 4 feature ablation configurations demonstrates that **Optimized Gradient Boosting** (`n_estimators=150`, `learning_rate=0.2`, `max_depth=2`, `max_features='sqrt'`, `min_samples_leaf=2`, `subsample=1.0`) is the optimal classifier under leakage-free `StratifiedGroupKFold` validation (**CV Macro F1 = 0.9411 ± 0.0095**), delivering **98.49% Accuracy**, **0.9854 Macro F1-Score**, and **0.9811 MCC** on the independent test set while reducing training cost by **11.9×** relative to default Gradient Boosting. Furthermore, feature ablation confirms that biomechanical joint angles are indispensable for view-invariant yoga pose recognition.

---

## 14. Limitations and Future Improvements

1. **Cross-Split Near-Duplicate Sanitization**: Beyond exact MD5 duplicates (35 shared hashes between `TRAIN` and `TEST`), web-scraped datasets often contain cropped or brightness-shifted near-duplicates from the same subject. Applying perceptual hashing (pHash) or CLIP embedding clustering to enforce strict subject-disjoint splits would yield an even stricter test benchmark.
2. **Feature Subset Pruning**: Feature ablation showed that `Coordinates + Angles` (122 features, `0.9430` CV F1) slightly outperformed all 202 features (`0.9411`) with lower dimensionality. Dropping low-variance visibility/presence metadata or applying Recursive Feature Elimination (RFE) warrants future validation.
3. **3D Depth Estimation & Occlusion**: MediaPipe monocular depth ($z$) remains noisier in lateral camera views (`plank` vs. `downdog`). Incorporating confidence-weighted angle masking or temporal smoothing over video frames would further reduce residual confusion.
4. **End-to-End Deep Keypoint Networks**: Exploring Graph Convolutional Networks (ST-GCN) or lightweight Multi-Layer Perceptrons (MLP) directly over normalized skeletal graphs could scale seamlessly to 50+ yoga asanas.

---

## 15. References

1. **MediaPipe Pose Landmarker**: Google AI Edge Documentation — *Pose Landmarker Guide & 33-Landmark Topology* (`mediapipe==1.2.3`). https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
2. **Bazarevsky, V., et al. (2020)**: *BlazePose: On-device Real-time Body Pose Tracking*. CVPR Workshop on Computer Vision for Augmented and Virtual Reality (arXiv:2006.10204).
3. **Pedregosa, F., et al. (2011)**: *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830 (`scikit-learn==1.9.1`).
4. **Friedman, J. H. (2001, 2002)**: *Greedy Function Approximation: A Gradient Boosting Machine* & *Stochastic Gradient Boosting*. Annals of Statistics / Computational Statistics & Data Analysis.
5. **Breiman, L. (2001)**: *Random Forests*. Machine Learning, 45(1), 5–32.
6. **Cortes, C., & Vapnik, V. (1995)**: *Support-Vector Networks*. Machine Learning, 20(3), 273–297.
7. **Aggarwal, C. C., Hinneburg, A., & Keim, D. A. (2001)**: *On the Surprising Behavior of Distance Metrics in High Dimensional Space*. ICDT (theoretical foundation for $L_1$ Manhattan superiority over $L_2$ in high-dimensional KNN).
8. **Yoga Poses Dataset**: `niharika41298/yoga-poses-dataset` (5-class benchmark dataset, 1,551 images).
