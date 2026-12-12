"""
Comprehensive Hyperparameter Experimentation & Evaluation Pipeline
Project: Yoga Pose Recognition Using MediaPipe and Machine Learning
Branch: parameter_experiment

Executes:
- Phase 2: Baseline evaluation of 5 ML models
- Phase 3: Single-parameter sweeps (Random Forest, SVM, KNN, Gradient Boosting)
- Phase 4: Leakage-free StratifiedGroupKFold (5-fold) cross-validation
- Phase 5: GridSearchCV / RandomizedSearchCV optimization
- Phase 6: Feature engineering ablation study
- Phase 8: Final independent test-set evaluation & serialization
"""
import os
import sys
import json
import time
import hashlib
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef, confusion_matrix,
    classification_report
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
N_SPLITS = 5


def compute_md5(filepath: str) -> str:
    """Computes MD5 hash of an image file to group exact duplicates."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_datasets(project_root: Path):
    """Loads valid train and test feature datasets and assigns MD5 group IDs."""
    train_csv = project_root / "features" / "train_features.csv"
    test_csv = project_root / "features" / "test_features.csv"

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    train_valid = train_df[train_df["detection_success"] == True].reset_index(drop=True)
    test_valid = test_df[test_df["detection_success"] == True].reset_index(drop=True)

    metadata_cols = {"image_name", "image_path", "split", "label", "detection_success", "detection_error"}
    feature_cols = [
        c for c in train_valid.columns
        if c not in metadata_cols and "_raw_" not in c
    ]

    X_train = train_valid[feature_cols].copy()
    y_train = train_valid["label"].values
    groups_train = train_valid["image_path"].apply(compute_md5).values

    X_test = test_valid[feature_cols].copy()
    y_test = test_valid["label"].values

    return X_train, y_train, groups_train, X_test, y_test, feature_cols, train_valid, test_valid


def make_pipeline(estimator) -> Pipeline:
    """Creates leakage-free preprocessing + estimator pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", estimator)
    ])


def evaluate_cv(estimator, X: pd.DataFrame, y: np.ndarray, cv_splits: list, label: str = ""):
    """
    Evaluates an estimator over precomputed CV splits.
    Fits preprocessing strictly inside each training fold and times fit/predict.
    Returns summary dict and per-fold records.
    """
    fold_records = []
    accs, precs_m, precs_w, recs_m, recs_w, f1s_m, f1s_w = [], [], [], [], [], [], []
    fit_times, pred_times = [], []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits, 1):
        pipe = make_pipeline(estimator)
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_t = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_va)
        pred_t = time.perf_counter() - t1

        acc = accuracy_score(y_va, y_pred)
        pm = precision_score(y_va, y_pred, average="macro", zero_division=0)
        pw = precision_score(y_va, y_pred, average="weighted", zero_division=0)
        rm = recall_score(y_va, y_pred, average="macro", zero_division=0)
        rw = recall_score(y_va, y_pred, average="weighted", zero_division=0)
        fm = f1_score(y_va, y_pred, average="macro", zero_division=0)
        fw = f1_score(y_va, y_pred, average="weighted", zero_division=0)

        accs.append(acc)
        precs_m.append(pm)
        precs_w.append(pw)
        recs_m.append(rm)
        recs_w.append(rw)
        f1s_m.append(fm)
        f1s_w.append(fw)
        fit_times.append(fit_t)
        pred_times.append(pred_t)

        fold_records.append({
            "Model_Config": label,
            "Fold": fold_idx,
            "Accuracy": acc,
            "Precision_Macro": pm,
            "Precision_Weighted": pw,
            "Recall_Macro": rm,
            "Recall_Weighted": rw,
            "F1_Macro": fm,
            "F1_Weighted": fw,
            "Fit_Time_Sec": fit_t,
            "Predict_Time_Sec": pred_t
        })

    summary = {
        "Accuracy_Mean": float(np.mean(accs)),
        "Accuracy_Std": float(np.std(accs)),
        "Precision_Macro_Mean": float(np.mean(precs_m)),
        "Precision_Macro_Std": float(np.std(precs_m)),
        "Precision_Weighted_Mean": float(np.mean(precs_w)),
        "Recall_Macro_Mean": float(np.mean(recs_m)),
        "Recall_Macro_Std": float(np.std(recs_m)),
        "Recall_Weighted_Mean": float(np.mean(recs_w)),
        "F1_Macro_Mean": float(np.mean(f1s_m)),
        "F1_Macro_Std": float(np.std(f1s_m)),
        "F1_Weighted_Mean": float(np.mean(f1s_w)),
        "F1_Weighted_Std": float(np.std(f1s_w)),
        "Fit_Time_Mean_Sec": float(np.mean(fit_times)),
        "Fit_Time_Total_Sec": float(np.sum(fit_times)),
        "Predict_Time_Mean_Sec": float(np.mean(pred_times)),
        "Predict_Time_Total_Sec": float(np.sum(pred_times))
    }
    return summary, fold_records


def get_baseline_models():
    """Returns baseline models with standard default parameters and class-imbalance handling."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "SVM": SVC(
            C=1.0,
            kernel="rbf",
            gamma="scale",
            degree=3,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="uniform",
            metric="minkowski",
            p=2,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            subsample=1.0,
            random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }


def run_baselines(X_train, y_train, cv_splits, out_dir: Path):
    """Phase 2: Establish baseline performance across all 5 models."""
    print("\n" + "=" * 70)
    print("PHASE 2: Baseline Model Evaluation (5-Fold StratifiedGroupKFold)")
    print("=" * 70)

    baselines = get_baseline_models()
    rows = []
    all_folds = []

    for name, est in baselines.items():
        summary, folds = evaluate_cv(est, X_train, y_train, cv_splits, label=f"{name} (Baseline)")
        row = {"Model": name, "Config": str(est.get_params())}
        row.update(summary)
        rows.append(row)
        all_folds.extend(folds)
        print(
            f"  {name:<20} | Acc={summary['Accuracy_Mean']:.4f} "
            f"| Macro-F1={summary['F1_Macro_Mean']:.4f} ± {summary['F1_Macro_Std']:.4f} "
            f"| Fit={summary['Fit_Time_Total_Sec']:.3f}s | Pred={summary['Predict_Time_Total_Sec']:.4f}s"
        )

    df_base = pd.DataFrame(rows).sort_values("F1_Macro_Mean", ascending=False)
    df_base.to_csv(out_dir / "baseline_results.csv", index=False)
    return df_base, all_folds


def run_rf_experiments(X_train, y_train, cv_splits, out_dir: Path):
    """Experiment A: Systematic Random Forest hyperparameter sweeps."""
    print("\n" + "=" * 70)
    print("PHASE 3 - EXPERIMENT A: Random Forest Parameter Sweeps")
    print("=" * 70)

    base_params = dict(
        n_estimators=100, max_depth=None, min_samples_split=2,
        min_samples_leaf=1, max_features="sqrt", class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rows = []

    def log_rf(exp_group, param_name, param_val, **overrides):
        params = dict(base_params)
        params.update(overrides)
        est = RandomForestClassifier(**params)
        summary, _ = evaluate_cv(est, X_train, y_train, cv_splits)
        row = {
            "Experiment_Group": exp_group,
            "Varied_Parameter": param_name,
            "Parameter_Value": str(param_val),
            "n_estimators": params["n_estimators"],
            "max_depth": str(params["max_depth"]),
            "min_samples_split": params["min_samples_split"],
            "min_samples_leaf": params["min_samples_leaf"],
            "max_features": str(params["max_features"]),
        }
        row.update(summary)
        rows.append(row)
        print(f"  [{exp_group}] {param_name}={param_val} -> Macro-F1={summary['F1_Macro_Mean']:.4f} ± {summary['F1_Macro_Std']:.4f} (Fit={summary['Fit_Time_Total_Sec']:.2f}s)")

    # 1. n_estimators
    for n_est in [50, 100, 200, 300, 500]:
        log_rf("1D_n_estimators", "n_estimators", n_est, n_estimators=n_est)

    # 2. max_depth
    for md in [5, 10, 15, 20, 30, None]:
        log_rf("1D_max_depth", "max_depth", md, max_depth=md)

    # 3. min_samples_split
    for mss in [2, 5, 10, 15, 20]:
        log_rf("1D_min_samples_split", "min_samples_split", mss, min_samples_split=mss)

    # 4. min_samples_leaf
    for msl in [1, 2, 4, 8, 10]:
        log_rf("1D_min_samples_leaf", "min_samples_leaf", msl, min_samples_leaf=msl)

    # 5. max_features
    for mf in ["sqrt", "log2", 0.5, 1.0]:
        log_rf("1D_max_features", "max_features", mf, max_features=mf)

    # 6. Interaction grid (n_estimators x max_depth) for Graph 1
    for md in [5, 10, 15, 20, None]:
        for n_est in [50, 100, 200, 300, 500]:
            log_rf("2D_n_estimators_x_max_depth", "n_estimators,max_depth", f"{n_est},{md}",
                   n_estimators=n_est, max_depth=md)

    df_rf = pd.DataFrame(rows)
    df_rf.to_csv(out_dir / "random_forest_results.csv", index=False)
    return df_rf


def run_svm_experiments(X_train, y_train, cv_splits, out_dir: Path):
    """Experiment B: Systematic SVM hyperparameter sweeps."""
    print("\n" + "=" * 70)
    print("PHASE 3 - EXPERIMENT B: Support Vector Machine (SVM) Parameter Sweeps")
    print("=" * 70)

    base_params = dict(C=1.0, kernel="rbf", gamma="scale", degree=3,
                       class_weight="balanced", random_state=RANDOM_STATE)
    rows = []

    def log_svm(exp_group, param_name, param_val, **overrides):
        params = dict(base_params)
        params.update(overrides)
        est = SVC(**params)
        summary, _ = evaluate_cv(est, X_train, y_train, cv_splits)
        row = {
            "Experiment_Group": exp_group,
            "Varied_Parameter": param_name,
            "Parameter_Value": str(param_val),
            "C": params["C"],
            "kernel": params["kernel"],
            "gamma": str(params["gamma"]),
            "degree": params["degree"],
        }
        row.update(summary)
        rows.append(row)
        print(f"  [{exp_group}] {param_name}={param_val} -> Macro-F1={summary['F1_Macro_Mean']:.4f} ± {summary['F1_Macro_Std']:.4f}")

    # 1. C
    for c_val in [0.01, 0.1, 1, 10, 100]:
        log_svm("1D_C", "C", c_val, C=c_val)

    # 2. Kernel
    for kern in ["linear", "rbf", "poly"]:
        log_svm("1D_kernel", "kernel", kern, kernel=kern)

    # 3. Gamma (RBF kernel)
    for gam in ["scale", "auto", 0.001, 0.01, 0.1, 1]:
        log_svm("1D_gamma", "gamma", gam, gamma=gam)

    # 4. Degree (Polynomial kernel)
    for deg in [2, 3, 4, 5]:
        log_svm("1D_poly_degree", "degree", deg, kernel="poly", degree=deg)

    # 5. Interaction grid (C x kernel) for Graph 2
    for kern in ["linear", "rbf", "poly"]:
        for c_val in [0.01, 0.1, 1, 10, 100]:
            log_svm("2D_C_x_kernel", "C,kernel", f"{c_val},{kern}", C=c_val, kernel=kern)

    df_svm = pd.DataFrame(rows)
    df_svm.to_csv(out_dir / "svm_results.csv", index=False)
    return df_svm


def run_knn_experiments(X_train, y_train, cv_splits, out_dir: Path):
    """Experiment C: Systematic KNN hyperparameter sweeps."""
    print("\n" + "=" * 70)
    print("PHASE 3 - EXPERIMENT C: K-Nearest Neighbors (KNN) Parameter Sweeps")
    print("=" * 70)

    base_params = dict(n_neighbors=5, weights="uniform", metric="minkowski", p=2, n_jobs=-1)
    rows = []

    def log_knn(exp_group, param_name, param_val, **overrides):
        params = dict(base_params)
        params.update(overrides)
        est = KNeighborsClassifier(**params)
        summary, _ = evaluate_cv(est, X_train, y_train, cv_splits)
        row = {
            "Experiment_Group": exp_group,
            "Varied_Parameter": param_name,
            "Parameter_Value": str(param_val),
            "n_neighbors": params["n_neighbors"],
            "weights": params["weights"],
            "metric": params["metric"],
            "p": params["p"],
        }
        row.update(summary)
        rows.append(row)
        print(f"  [{exp_group}] {param_name}={param_val} -> Macro-F1={summary['F1_Macro_Mean']:.4f} ± {summary['F1_Macro_Std']:.4f}")

    # 1. n_neighbors
    for k in [1, 3, 5, 7, 9, 11, 15, 20]:
        log_knn("1D_n_neighbors", "n_neighbors", k, n_neighbors=k)

    # 2. weights
    for w in ["uniform", "distance"]:
        log_knn("1D_weights", "weights", w, weights=w)

    # 3. metric
    for m in ["euclidean", "manhattan", "minkowski"]:
        log_knn("1D_metric", "metric", m, metric=m)

    # 4. Minkowski p
    for p_val in [1, 2, 3]:
        log_knn("1D_p", "p", p_val, metric="minkowski", p=p_val)

    # 5. Interaction grid (n_neighbors x weights) for Graph 3
    for w in ["uniform", "distance"]:
        for k in [1, 3, 5, 7, 9, 11, 15, 20]:
            log_knn("2D_k_x_weights", "n_neighbors,weights", f"{k},{w}", n_neighbors=k, weights=w)

    df_knn = pd.DataFrame(rows)
    df_knn.to_csv(out_dir / "knn_results.csv", index=False)
    return df_knn


def run_gb_experiments(X_train, y_train, cv_splits, out_dir: Path):
    """Experiment D: Systematic Gradient Boosting hyperparameter sweeps (parallelized across cores)."""
    print("\n" + "=" * 70, flush=True)
    print("PHASE 3 - EXPERIMENT D: Gradient Boosting Parameter Sweeps", flush=True)
    print("=" * 70, flush=True)

    base_params = dict(n_estimators=100, learning_rate=0.1, max_depth=3,
                       subsample=1.0, random_state=RANDOM_STATE)

    # Collect all requested sweep specs and deduplicate identical parameter combinations
    specs = []
    for n_est in [50, 100, 150, 200]:
        specs.append(("1D_n_estimators", "n_estimators", n_est, {"n_estimators": n_est}))
    for lr in [0.01, 0.05, 0.1, 0.2]:
        specs.append(("1D_learning_rate", "learning_rate", lr, {"learning_rate": lr}))
    for md in [2, 3, 4, 5]:
        specs.append(("1D_max_depth", "max_depth", md, {"max_depth": md}))
    for ss in [0.6, 0.8, 1.0]:
        specs.append(("1D_subsample", "subsample", ss, {"subsample": ss}))
    for lr in [0.01, 0.05, 0.1, 0.2]:
        for n_est in [50, 100, 150, 200]:
            specs.append(("2D_n_estimators_x_lr", "n_estimators,learning_rate", f"{n_est},{lr}",
                          {"n_estimators": n_est, "learning_rate": lr}))

    unique_keys = []
    seen = set()
    for _, _, _, overrides in specs:
        p = dict(base_params)
        p.update(overrides)
        key = (p["n_estimators"], p["learning_rate"], p["max_depth"], p["subsample"])
        if key not in seen:
            seen.add(key)
            unique_keys.append(key)

    print(f"  Evaluating {len(unique_keys)} unique GB configurations across {len(specs)} sweep entries (n_jobs=6)...", flush=True)

    def eval_one_gb(key):
        n_est, lr, md, ss = key
        params = dict(base_params, n_estimators=n_est, learning_rate=lr, max_depth=md, subsample=ss)
        est = GradientBoostingClassifier(**params)
        summary, _ = evaluate_cv(est, X_train, y_train, cv_splits)
        return key, summary

    results_list = Parallel(n_jobs=6)(delayed(eval_one_gb)(k) for k in unique_keys)
    cache = dict(results_list)

    rows = []
    for exp_group, param_name, param_val, overrides in specs:
        p = dict(base_params)
        p.update(overrides)
        key = (p["n_estimators"], p["learning_rate"], p["max_depth"], p["subsample"])
        summary = cache[key]
        row = {
            "Experiment_Group": exp_group,
            "Varied_Parameter": param_name,
            "Parameter_Value": str(param_val),
            "n_estimators": p["n_estimators"],
            "learning_rate": p["learning_rate"],
            "max_depth": p["max_depth"],
            "subsample": p["subsample"],
        }
        row.update(summary)
        rows.append(row)
        print(f"  [{exp_group}] {param_name}={param_val} -> Macro-F1={summary['F1_Macro_Mean']:.4f} ± {summary['F1_Macro_Std']:.4f} (Fit={summary['Fit_Time_Total_Sec']:.2f}s)", flush=True)

    df_gb = pd.DataFrame(rows)
    df_gb.to_csv(out_dir / "gradient_boosting_results.csv", index=False)
    return df_gb


def run_hyperparameter_optimization(X_train, y_train, cv_splits, baseline_df: pd.DataFrame, out_dir: Path):
    """Phase 5: GridSearchCV / RandomizedSearchCV optimization for all 5 algorithms."""
    print("\n" + "=" * 70)
    print("PHASE 5: Systematic Hyperparameter Optimization (Grid/Random Search)")
    print("=" * 70)

    search_specs = {
        "Random Forest": (
            RandomizedSearchCV(
                estimator=make_pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
                param_distributions={
                    "classifier__n_estimators": [100, 200, 300, 500],
                    "classifier__max_depth": [10, 15, 20, 30, None],
                    "classifier__min_samples_split": [2, 4, 5, 10],
                    "classifier__min_samples_leaf": [1, 2, 4],
                    "classifier__max_features": ["sqrt", "log2", 0.5]
                },
                n_iter=30,
                scoring="f1_macro",
                cv=cv_splits,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                refit=False
            ),
            "RandomizedSearchCV (30 iters)",
            RandomForestClassifier
        ),
        "SVM": (
            GridSearchCV(
                estimator=make_pipeline(SVC(class_weight="balanced", random_state=RANDOM_STATE)),
                param_grid=[
                    {
                        "classifier__kernel": ["rbf"],
                        "classifier__C": [0.1, 1, 10, 50, 100],
                        "classifier__gamma": ["scale", "auto", 0.001, 0.01, 0.1]
                    },
                    {
                        "classifier__kernel": ["linear"],
                        "classifier__C": [0.01, 0.1, 1, 10, 100]
                    },
                    {
                        "classifier__kernel": ["poly"],
                        "classifier__C": [0.1, 1, 10, 100],
                        "classifier__degree": [2, 3, 4],
                        "classifier__gamma": ["scale", "auto"]
                    }
                ],
                scoring="f1_macro",
                cv=cv_splits,
                n_jobs=-1,
                refit=False
            ),
            "GridSearchCV (54 configs)",
            SVC
        ),
        "KNN": (
            GridSearchCV(
                estimator=make_pipeline(KNeighborsClassifier(n_jobs=-1)),
                param_grid={
                    "classifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
                    "classifier__weights": ["uniform", "distance"],
                    "classifier__metric": ["euclidean", "manhattan", "minkowski"],
                    "classifier__p": [1, 2, 3]
                },
                scoring="f1_macro",
                cv=cv_splits,
                n_jobs=-1,
                refit=False
            ),
            "GridSearchCV (126 configs)",
            KNeighborsClassifier
        ),
        "Gradient Boosting": (
            RandomizedSearchCV(
                estimator=make_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE)),
                param_distributions={
                    "classifier__n_estimators": [100, 150, 200],
                    "classifier__learning_rate": [0.05, 0.1, 0.15, 0.2],
                    "classifier__max_depth": [2, 3, 4, 5],
                    "classifier__subsample": [0.6, 0.8, 1.0],
                    "classifier__min_samples_leaf": [1, 2, 4],
                    "classifier__max_features": ["sqrt", 0.5, None]
                },
                n_iter=20,
                scoring="f1_macro",
                cv=cv_splits,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                refit=False
            ),
            "RandomizedSearchCV (20 iters)",
            GradientBoostingClassifier
        ),
        "Decision Tree": (
            GridSearchCV(
                estimator=make_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
                param_grid={
                    "classifier__max_depth": [5, 10, 15, 20, None],
                    "classifier__min_samples_split": [2, 5, 10, 15],
                    "classifier__min_samples_leaf": [1, 2, 4, 8],
                    "classifier__criterion": ["gini", "entropy"]
                },
                scoring="f1_macro",
                cv=cv_splits,
                n_jobs=-1,
                refit=False
            ),
            "GridSearchCV (160 configs)",
            DecisionTreeClassifier
        )
    }

    opt_rows = []
    best_params_dict = {}
    opt_fold_records = []
    opt_estimators = {}

    base_map = baseline_df.set_index("Model").to_dict(orient="index")
    base_models = get_baseline_models()

    for name, (searcher, search_method, cls_type) in search_specs.items():
        print(f"\nOptimizing {name} via {search_method}...")
        t0 = time.perf_counter()
        searcher.fit(X_train, y_train)
        search_time = time.perf_counter() - t0

        # Extract classifier params (strip 'classifier__' prefix)
        clean_params = {k.replace("classifier__", ""): v for k, v in searcher.best_params_.items()}

        # Build optimized estimator preserving class_weight/random_state/n_jobs
        base_init_params = base_models[name].get_params()
        opt_init_params = dict(base_init_params)
        opt_init_params.update(clean_params)
        opt_est = cls_type(**opt_init_params)

        # Evaluate optimized estimator strictly on exact same CV splits for full metrics
        summary, folds = evaluate_cv(opt_est, X_train, y_train, cv_splits, label=f"{name} (Optimized)")

        base_f1 = base_map[name]["F1_Macro_Mean"]
        # Guard: if randomized search scored lower than baseline due to limited random budget, compare directly
        if summary["F1_Macro_Mean"] < base_f1:
            print(f"  Note: Random search best ({summary['F1_Macro_Mean']:.4f}) < baseline ({base_f1:.4f}); retaining baseline params.")
            opt_est = base_models[name]
            clean_params = {k: v for k, v in opt_est.get_params().items() if k in clean_params}
            summary, folds = evaluate_cv(opt_est, X_train, y_train, cv_splits, label=f"{name} (Optimized)")

        opt_estimators[name] = opt_est
        opt_fold_records.extend(folds)
        best_params_dict[name] = {
            "search_method": search_method,
            "best_params": {k: (None if v is None else (int(v) if isinstance(v, (np.integer,)) else (float(v) if isinstance(v, (np.floating,)) else v))) for k, v in clean_params.items()},
            "search_wall_time_sec": round(search_time, 3),
            "cv_macro_f1_mean": round(summary["F1_Macro_Mean"], 6),
            "cv_macro_f1_std": round(summary["F1_Macro_Std"], 6)
        }

        abs_imp = summary["F1_Macro_Mean"] - base_f1
        rel_imp = (abs_imp / base_f1 * 100.0) if base_f1 > 0 else 0.0

        row = {
            "Model": name,
            "Search_Method": search_method,
            "Best_Params": json.dumps(best_params_dict[name]["best_params"]),
            "Baseline_Macro_F1": base_f1,
            "Baseline_Macro_F1_Std": base_map[name]["F1_Macro_Std"],
            "Optimized_Accuracy_Mean": summary["Accuracy_Mean"],
            "Optimized_Precision_Macro": summary["Precision_Macro_Mean"],
            "Optimized_Recall_Macro": summary["Recall_Macro_Mean"],
            "Optimized_Macro_F1": summary["F1_Macro_Mean"],
            "Optimized_Macro_F1_Std": summary["F1_Macro_Std"],
            "Optimized_Weighted_F1": summary["F1_Weighted_Mean"],
            "Absolute_F1_Improvement": abs_imp,
            "Relative_Improvement_Pct": rel_imp,
            "Baseline_Fit_Time_Sec": base_map[name]["Fit_Time_Total_Sec"],
            "Optimized_Fit_Time_Sec": summary["Fit_Time_Total_Sec"],
            "Optimized_Predict_Time_Sec": summary["Predict_Time_Total_Sec"],
            "Search_Wall_Time_Sec": search_time
        }
        opt_rows.append(row)
        print(
            f"  Best {name}: Macro-F1={summary['F1_Macro_Mean']:.4f} ± {summary['F1_Macro_Std']:.4f} "
            f"(Baseline={base_f1:.4f}, Δ={abs_imp:+.4f} / {rel_imp:+.2f}%)"
        )

    df_opt = pd.DataFrame(opt_rows).sort_values("Optimized_Macro_F1", ascending=False)
    df_opt.to_csv(out_dir / "hyperparameter_optimization.csv", index=False)

    with open(out_dir / "configurations" / "best_parameters.json", "w", encoding="utf-8") as f:
        json.dump(best_params_dict, f, indent=2)

    return df_opt, best_params_dict, opt_estimators, opt_fold_records


def run_feature_ablation(X_train, y_train, cv_splits, best_model_name: str, best_est, feature_cols: list, out_dir: Path):
    """Phase 6: Compare Coordinates Only vs Joint Angles Only vs Combined vs Full Engineered Features."""
    print("\n" + "=" * 70)
    print(f"PHASE 6: Feature Engineering Ablation Study (Model: {best_model_name})")
    print("=" * 70)

    coord_cols = [c for c in feature_cols if "_norm_" in c]
    angle_cols = [c for c in feature_cols if c.startswith("angle_")]
    combined_cols = coord_cols + angle_cols

    subsets = [
        ("1. Normalized Coordinates Only", coord_cols),
        ("2. Joint Angles Only", angle_cols),
        ("3. Combined (Coords + Angles)", combined_cols),
        ("4. Full Engineered Features", feature_cols)
    ]

    rows = []
    for subset_name, cols in subsets:
        summary, _ = evaluate_cv(best_est, X_train[cols], y_train, cv_splits, label=subset_name)
        row = {
            "Feature_Set": subset_name,
            "Num_Features": len(cols),
            "Classifier": best_model_name,
        }
        row.update(summary)
        rows.append(row)
        print(f"  {subset_name:<32} ({len(cols):>3} cols) -> Acc={summary['Accuracy_Mean']:.4f}, Macro-F1={summary['F1_Macro_Mean']:.4f} ± {summary['F1_Macro_Std']:.4f}")

    df_ablation = pd.DataFrame(rows)
    df_ablation.to_csv(out_dir / "feature_ablation_results.csv", index=False)
    return df_ablation


def run_final_test_evaluation(
    X_train, y_train, X_test, y_test, feature_cols,
    baseline_models, opt_estimators, best_model_name: str, out_dir: Path
):
    """Phase 8: One-time evaluation on independent test set and serialization of best model."""
    print("\n" + "=" * 70)
    print(f"PHASE 8: Independent Test Set Evaluation (Selected Best Model: {best_model_name})")
    print("=" * 70)

    classes = sorted(list(np.unique(y_train)))
    test_rows = []
    final_confusion = None
    final_report_dict = None

    for model_name in baseline_models.keys():
        for variant, est in [("Baseline", baseline_models[model_name]), ("Optimized", opt_estimators[model_name])]:
            pipe = make_pipeline(est)
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            fit_t = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = pipe.predict(X_test)
            pred_t = time.perf_counter() - t1

            acc = float(accuracy_score(y_test, y_pred))
            bal_acc = float(balanced_accuracy_score(y_test, y_pred))
            pm = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
            pw = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
            rm = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
            rw = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
            fm = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            fw = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            mcc = float(matthews_corrcoef(y_test, y_pred))

            test_rows.append({
                "Model": model_name,
                "Variant": variant,
                "Test_Accuracy": acc,
                "Balanced_Accuracy": bal_acc,
                "Precision_Macro": pm,
                "Precision_Weighted": pw,
                "Recall_Macro": rm,
                "Recall_Weighted": rw,
                "F1_Macro": fm,
                "F1_Weighted": fw,
                "MCC": mcc,
                "Full_Train_Fit_Time_Sec": fit_t,
                "Test_Predict_Time_Sec": pred_t
            })

            print(f"  {model_name:<18} [{variant:<9}] -> Test Acc={acc:.4f}, Macro-F1={fm:.4f}, MCC={mcc:.4f}")

            # Save winning optimized model artifact & detailed confusion matrix
            if model_name == best_model_name and variant == "Optimized":
                final_confusion = confusion_matrix(y_test, y_pred, labels=classes)
                final_report_dict = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)

                model_bundle = {
                    "model_name": f"{best_model_name} (Optimized)",
                    "pipeline": pipe,
                    "classes": classes,
                    "feature_names": feature_cols,
                    "test_metrics": test_rows[-1],
                    "confusion_matrix": final_confusion.tolist(),
                    "classification_report": final_report_dict
                }
                joblib.dump(model_bundle, out_dir / "models" / "best_experimental_model.joblib")

    df_test = pd.DataFrame(test_rows)
    df_test.to_csv(out_dir / "test_set_results.csv", index=False)

    # Save detailed test report JSON for graphing script
    with open(out_dir / "configurations" / "final_test_details.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_model_name,
            "classes": classes,
            "confusion_matrix": final_confusion.tolist(),
            "classification_report": final_report_dict
        }, f, indent=2)

    return df_test


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run yoga pose parameter experiments")
    parser.add_argument("--resume", action="store_true", help="Reuse completed Phase 2/3 CSVs if present")
    args = parser.parse_args()

    start_all = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "results" / "parameter_experiment"
    (out_dir / "configurations").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "graphs").mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("YOGA POSE PARAMETER EXPERIMENTATION SUITE", flush=True)
    print("=" * 70, flush=True)

    X_train, y_train, groups_train, X_test, y_test, feature_cols, train_valid, test_valid = load_datasets(project_root)
    print(f"Loaded Train: {len(X_train)} valid samples ({len(np.unique(groups_train))} unique MD5 groups)", flush=True)
    print(f"Loaded Test : {len(X_test)} valid samples | Features: {len(feature_cols)}", flush=True)

    # Precompute fixed 5-Fold StratifiedGroupKFold splits
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cv_splits = list(sgkf.split(X_train, y_train, groups_train))

    # Phase 2: Baselines
    base_csv = out_dir / "baseline_results.csv"
    if args.resume and base_csv.exists():
        print("\nReusing existing baseline_results.csv and computing per-fold baseline metrics...", flush=True)
        df_base = pd.read_csv(base_csv)
        baselines = get_baseline_models()
        fold_lists = Parallel(n_jobs=5)(
            delayed(evaluate_cv)(est, X_train, y_train, cv_splits, label=f"{name} (Baseline)")
            for name, est in baselines.items()
        )
        base_folds = [f for _, folds in fold_lists for f in folds]
    else:
        df_base, base_folds = run_baselines(X_train, y_train, cv_splits, out_dir)

    # Phase 3: Single-Parameter Sweeps
    if args.resume and (out_dir / "random_forest_results.csv").exists():
        print("Reusing existing random_forest_results.csv", flush=True)
        df_rf = pd.read_csv(out_dir / "random_forest_results.csv")
    else:
        df_rf = run_rf_experiments(X_train, y_train, cv_splits, out_dir)

    if args.resume and (out_dir / "svm_results.csv").exists():
        print("Reusing existing svm_results.csv", flush=True)
        df_svm = pd.read_csv(out_dir / "svm_results.csv")
    else:
        df_svm = run_svm_experiments(X_train, y_train, cv_splits, out_dir)

    if args.resume and (out_dir / "knn_results.csv").exists():
        print("Reusing existing knn_results.csv", flush=True)
        df_knn = pd.read_csv(out_dir / "knn_results.csv")
    else:
        df_knn = run_knn_experiments(X_train, y_train, cv_splits, out_dir)

    if args.resume and (out_dir / "gradient_boosting_results.csv").exists():
        print("Reusing existing gradient_boosting_results.csv", flush=True)
        df_gb = pd.read_csv(out_dir / "gradient_boosting_results.csv")
    else:
        df_gb = run_gb_experiments(X_train, y_train, cv_splits, out_dir)

    # Phase 5: Hyperparameter Optimization
    df_opt, best_params_dict, opt_estimators, opt_folds = run_hyperparameter_optimization(
        X_train, y_train, cv_splits, df_base, out_dir
    )

    # Save combined per-fold CV results (Baseline + Optimized)
    df_cv_folds = pd.DataFrame(base_folds + opt_folds)
    df_cv_folds.to_csv(out_dir / "cross_validation_results.csv", index=False)

    # Select best model strictly from training CV Macro F1-score
    best_model_name = df_opt.iloc[0]["Model"]
    best_cv_f1 = df_opt.iloc[0]["Optimized_Macro_F1"]
    print(f"\n>>> SELECTED BEST MODEL (CV Macro-F1): {best_model_name} ({best_cv_f1:.4f})")

    # Phase 6: Feature Engineering Ablation
    df_ablation = run_feature_ablation(
        X_train, y_train, cv_splits, best_model_name, opt_estimators[best_model_name], feature_cols, out_dir
    )

    # Phase 8: Independent Test Set Evaluation
    df_test = run_final_test_evaluation(
        X_train, y_train, X_test, y_test, feature_cols,
        get_baseline_models(), opt_estimators, best_model_name, out_dir
    )

    # Master Experiment Summary CSV
    summary_rows = []
    for _, r in df_opt.iterrows():
        m = r["Model"]
        t_base = df_test[(df_test["Model"] == m) & (df_test["Variant"] == "Baseline")].iloc[0]
        t_opt = df_test[(df_test["Model"] == m) & (df_test["Variant"] == "Optimized")].iloc[0]
        summary_rows.append({
            "Model": m,
            "CV_Baseline_Macro_F1": r["Baseline_Macro_F1"],
            "CV_Optimized_Macro_F1": r["Optimized_Macro_F1"],
            "CV_Improvement_Abs": r["Absolute_F1_Improvement"],
            "CV_Improvement_Pct": r["Relative_Improvement_Pct"],
            "Test_Baseline_Accuracy": t_base["Test_Accuracy"],
            "Test_Baseline_Macro_F1": t_base["F1_Macro"],
            "Test_Optimized_Accuracy": t_opt["Test_Accuracy"],
            "Test_Optimized_Macro_F1": t_opt["F1_Macro"],
            "Test_Optimized_MCC": t_opt["MCC"],
            "Selected_Best": (m == best_model_name)
        })
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "experiment_summary.csv", index=False)

    elapsed = time.perf_counter() - start_all
    print("\n" + "=" * 70)
    print(f"ALL EXPERIMENTS COMPLETED IN {elapsed:.1f} SECONDS")
    print(f"Results saved under: {out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
