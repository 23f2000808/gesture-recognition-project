"""
Experimental Visualization Generator
Generates all 10 high-resolution PNG graphs for Phase 7 & Phase 10 from actual experimental CSV/JSON outputs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def set_academic_style():
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 10.5
    plt.rcParams["axes.titlesize"] = 12.5
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 9.5
    plt.rcParams["figure.dpi"] = 300


def plot_random_forest(out_dir: Path, graphs_dir: Path):
    """Graph 1: Random Forest Parameter Analysis (n_estimators vs Macro F1 by max_depth + fit time scaling)."""
    df = pd.read_csv(out_dir / "random_forest_results.csv", keep_default_na=False)
    df_2d = df[df["Experiment_Group"] == "2D_n_estimators_x_max_depth"].copy()
    df_2d["n_estimators"] = df_2d["n_estimators"].astype(int)
    df_2d["F1_Macro_Mean"] = df_2d["F1_Macro_Mean"].astype(float)
    df_2d["Fit_Time_Total_Sec"] = df_2d["Fit_Time_Total_Sec"].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: n_estimators vs Macro F1 by max_depth
    depth_order = ["5", "10", "15", "20", "None"]
    palette = sns.color_palette("viridis", n_colors=len(depth_order))
    for i, md in enumerate(depth_order):
        sub = df_2d[df_2d["max_depth"].astype(str) == md].sort_values("n_estimators")
        label = f"max_depth={md}" if md != "None" else "max_depth=None (Unlimited)"
        axes[0].plot(sub["n_estimators"], sub["F1_Macro_Mean"], marker="o", linewidth=2, label=label, color=palette[i])

    axes[0].set_title("A. Random Forest: Macro F1 vs. n_estimators & max_depth", fontweight="bold")
    axes[0].set_xlabel("Number of Estimators (n_estimators)")
    axes[0].set_ylabel("5-Fold CV Macro F1-Score")
    axes[0].set_xticks([50, 100, 200, 300, 500])
    axes[0].set_ylim(0.905, 0.946)
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Panel B: Fit Time vs n_estimators (max_depth=None) & 1D leaf/split comparison
    sub_none = df_2d[df_2d["max_depth"].astype(str) == "None"].sort_values("n_estimators")
    ax2 = axes[1]
    ax2.plot(sub_none["n_estimators"], sub_none["Fit_Time_Total_Sec"], marker="s", color="#e74c3c", linewidth=2.2, label="5-Fold Fit Time (s)")
    ax2.set_title("B. Random Forest: Training Time Scaling (max_depth=None)", fontweight="bold")
    ax2.set_xlabel("Number of Estimators (n_estimators)")
    ax2.set_ylabel("Total 5-Fold Fit Time (seconds)", color="#e74c3c")
    ax2.set_xticks([50, 100, 200, 300, 500])
    ax2.tick_params(axis="y", labelcolor="#e74c3c")
    ax2.grid(True, linestyle="--", alpha=0.6)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(sub_none["n_estimators"], sub_none["F1_Macro_Mean"], marker="o", color="#2980b9", linewidth=2, linestyle="--", label="Macro F1-Score")
    ax2_twin.set_ylabel("5-Fold CV Macro F1-Score", color="#2980b9")
    ax2_twin.tick_params(axis="y", labelcolor="#2980b9")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(graphs_dir / "random_forest_analysis.png", dpi=300)
    plt.close()


def plot_svm(out_dir: Path, graphs_dir: Path):
    """Graph 2: SVM Parameter Analysis (C vs Macro F1 by kernel + Gamma sensitivity)."""
    df = pd.read_csv(out_dir / "svm_results.csv")
    df_2d = df[df["Experiment_Group"] == "2D_C_x_kernel"].copy()
    df_gamma = df[df["Experiment_Group"] == "1D_gamma"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: C vs Macro F1 across kernels
    colors = {"linear": "#e67e22", "rbf": "#2980b9", "poly": "#27ae60"}
    for kern in ["linear", "rbf", "poly"]:
        sub = df_2d[df_2d["kernel"] == kern].sort_values("C")
        axes[0].plot(sub["C"], sub["F1_Macro_Mean"], marker="o", linewidth=2.2, label=f"Kernel: {kern.upper()}", color=colors[kern])

    axes[0].set_xscale("log")
    axes[0].set_title("A. SVM: Macro F1 vs. Regularization C across Kernels", fontweight="bold")
    axes[0].set_xlabel("Regularization Parameter C (log scale)")
    axes[0].set_ylabel("5-Fold CV Macro F1-Score")
    axes[0].set_xticks([0.01, 0.1, 1, 10, 100])
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Panel B: RBF Gamma sensitivity
    x_labels = df_gamma["Parameter_Value"].astype(str).tolist()
    x_pos = np.arange(len(x_labels))
    bars = axes[1].bar(x_pos, df_gamma["F1_Macro_Mean"], yerr=df_gamma["F1_Macro_Std"],
                       capsize=4, color="#3498db", alpha=0.88, edgecolor="#1f618d")
    axes[1].set_title("B. SVM (RBF, C=1.0): Effect of Gamma on Macro F1", fontweight="bold")
    axes[1].set_xlabel("Gamma Value")
    axes[1].set_ylabel("5-Fold CV Macro F1-Score")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_ylim(max(0.0, df_gamma["F1_Macro_Mean"].min() - 0.12), 1.02)
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    for b, val, sd in zip(bars, df_gamma["F1_Macro_Mean"], df_gamma["F1_Macro_Std"]):
        axes[1].text(b.get_x() + b.get_width()/2, val + sd + 0.015, f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(graphs_dir / "svm_analysis.png", dpi=300)
    plt.close()


def plot_knn(out_dir: Path, graphs_dir: Path):
    """Graph 3: KNN Parameter Analysis (n_neighbors vs Macro F1 comparing uniform & distance weights)."""
    df = pd.read_csv(out_dir / "knn_results.csv")
    df_2d = df[df["Experiment_Group"] == "2D_k_x_weights"].copy()
    df_metric = df[df["Experiment_Group"] == "1D_metric"].copy()
    df_p = df[df["Experiment_Group"] == "1D_p"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: n_neighbors vs Macro F1 by weights
    for w, col, marker in [("uniform", "#3498db", "o"), ("distance", "#e74c3c", "s")]:
        sub = df_2d[df_2d["weights"] == w].sort_values("n_neighbors")
        axes[0].plot(sub["n_neighbors"], sub["F1_Macro_Mean"], marker=marker, linewidth=2.2, label=f"weights='{w}'", color=col)

    axes[0].set_title("A. KNN: Macro F1 vs. Number of Neighbors (k) & Weighting", fontweight="bold")
    axes[0].set_xlabel("Number of Neighbors (n_neighbors)")
    axes[0].set_ylabel("5-Fold CV Macro F1-Score")
    axes[0].set_xticks([1, 3, 5, 7, 9, 11, 15, 20])
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Panel B: Metric & Minkowski p comparison
    labels = [f"metric={m}" for m in df_metric["Parameter_Value"]] + [f"minkowski (p={p})" for p in df_p["Parameter_Value"]]
    vals = list(df_metric["F1_Macro_Mean"]) + list(df_p["F1_Macro_Mean"])
    stds = list(df_metric["F1_Macro_Std"]) + list(df_p["F1_Macro_Std"])
    x_pos = np.arange(len(labels))
    bars = axes[1].bar(x_pos, vals, yerr=stds, capsize=4, color=["#1abc9c"]*3 + ["#9b59b6"]*3, alpha=0.88)
    axes[1].set_title("B. KNN (k=5): Distance Metric & Minkowski Power (p)", fontweight="bold")
    axes[1].set_ylabel("5-Fold CV Macro F1-Score")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    axes[1].set_ylim(max(0.75, min(vals) - 0.05), 0.98)
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    for b, val, sd in zip(bars, vals, stds):
        axes[1].text(b.get_x() + b.get_width()/2, val + sd + 0.005, f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(graphs_dir / "knn_analysis.png", dpi=300)
    plt.close()


def plot_gradient_boosting(out_dir: Path, graphs_dir: Path):
    """Graph 4: Gradient Boosting Parameter Analysis (n_estimators vs Macro F1 by learning_rate)."""
    df = pd.read_csv(out_dir / "gradient_boosting_results.csv")
    df_2d = df[df["Experiment_Group"] == "2D_n_estimators_x_lr"].copy()
    df_md = df[df["Experiment_Group"] == "1D_max_depth"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    lrs = [0.01, 0.05, 0.1, 0.2]
    palette = sns.color_palette("plasma", n_colors=len(lrs))
    for i, lr in enumerate(lrs):
        sub = df_2d[df_2d["learning_rate"] == lr].sort_values("n_estimators")
        axes[0].plot(sub["n_estimators"], sub["F1_Macro_Mean"], marker="o", linewidth=2.2, label=f"learning_rate={lr}", color=palette[i])

    axes[0].set_title("A. Gradient Boosting: Macro F1 vs. n_estimators & learning_rate", fontweight="bold")
    axes[0].set_xlabel("Number of Boosting Stages (n_estimators)")
    axes[0].set_ylabel("5-Fold CV Macro F1-Score")
    axes[0].set_xticks([50, 100, 150, 200])
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Panel B: max_depth effect
    x_pos = np.arange(len(df_md))
    bars = axes[1].bar(x_pos, df_md["F1_Macro_Mean"], yerr=df_md["F1_Macro_Std"], capsize=4, color="#2ecc71", alpha=0.88)
    axes[1].set_title("B. Gradient Boosting: Effect of Tree max_depth", fontweight="bold")
    axes[1].set_xlabel("Maximum Tree Depth (max_depth)")
    axes[1].set_ylabel("5-Fold CV Macro F1-Score")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(df_md["Parameter_Value"].astype(str))
    axes[1].set_ylim(max(0.80, df_md["F1_Macro_Mean"].min() - 0.04), 0.97)
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)
    for b, val, sd in zip(bars, df_md["F1_Macro_Mean"], df_md["F1_Macro_Std"]):
        axes[1].text(b.get_x() + b.get_width()/2, val + sd + 0.004, f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(graphs_dir / "gradient_boosting_analysis.png", dpi=300)
    plt.close()


def plot_baseline_vs_optimized(out_dir: Path, graphs_dir: Path):
    """Graph 5: Overall Model Comparison (Baseline vs Optimized across Accuracy, Precision, Recall, F1)."""
    df_base = pd.read_csv(out_dir / "baseline_results.csv")
    df_opt = pd.read_csv(out_dir / "hyperparameter_optimization.csv")

    models = df_opt["Model"].tolist()
    base_map = df_base.set_index("Model")
    opt_map = df_opt.set_index("Model")

    metrics = [
        ("Accuracy_Mean", "Optimized_Accuracy_Mean", "Accuracy"),
        ("Precision_Macro_Mean", "Optimized_Precision_Macro", "Macro Precision"),
        ("Recall_Macro_Mean", "Optimized_Recall_Macro", "Macro Recall"),
        ("F1_Macro_Mean", "Optimized_Macro_F1", "Macro F1-Score")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()
    x = np.arange(len(models))
    width = 0.35

    for idx, (b_col, o_col, title) in enumerate(metrics):
        ax = axes[idx]
        b_vals = [base_map.loc[m, b_col] for m in models]
        o_vals = [opt_map.loc[m, o_col] for m in models]

        b1 = ax.bar(x - width/2, b_vals, width, label="Baseline (Default)", color="#95a5a6", alpha=0.9)
        b2 = ax.bar(x + width/2, o_vals, width, label="Optimized (Tuned)", color="#2980b9", alpha=0.95)

        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(0.78, 1.01)
        ax.grid(axis="y", linestyle="--", alpha=0.6)
        if idx == 0:
            ax.legend(frameon=True, facecolor="white")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.3f}", ha="center", fontsize=8)
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.3f}", ha="center", fontsize=8, fontweight="bold")

    fig.suptitle("Overall 5-Fold Cross-Validation Performance: Baseline vs. Optimized Models", fontsize=14.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(graphs_dir / "baseline_vs_optimized.png", dpi=300)
    plt.close()


def plot_cross_validation_comparison(out_dir: Path, graphs_dir: Path):
    """Graph 6: Box plots showing distribution of F1-scores across folds for each model."""
    df_cv = pd.read_csv(out_dir / "cross_validation_results.csv")
    df_cv["Algorithm"] = df_cv["Model_Config"].apply(lambda s: s.split(" (")[0])
    df_cv["Variant"] = df_cv["Model_Config"].apply(lambda s: "Optimized" if "Optimized" in s else "Baseline")

    order = df_cv[df_cv["Variant"] == "Optimized"].groupby("Algorithm")["F1_Macro"].mean().sort_values(ascending=False).index.tolist()

    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df_cv, x="Algorithm", y="F1_Macro", hue="Variant", order=order,
                palette={"Baseline": "#bdc3c7", "Optimized": "#2ecc71"}, width=0.6, showfliers=False)
    sns.stripplot(data=df_cv, x="Algorithm", y="F1_Macro", hue="Variant", order=order,
                  dodge=True, palette={"Baseline": "#2c3e50", "Optimized": "#145a32"}, size=5, alpha=0.85, legend=False)

    plt.title("5-Fold StratifiedGroupKFold Macro F1-Score Distribution Across Folds", fontweight="bold", fontsize=13.5)
    plt.xlabel("Machine Learning Algorithm", fontweight="bold")
    plt.ylabel("Macro F1-Score per Fold", fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(title="Configuration", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(graphs_dir / "cross_validation_comparison.png", dpi=300)
    plt.close()


def plot_training_time_comparison(out_dir: Path, graphs_dir: Path):
    """Graph 7: Training time comparison for baseline and optimized configurations."""
    df_opt = pd.read_csv(out_dir / "hyperparameter_optimization.csv").sort_values("Optimized_Fit_Time_Sec", ascending=True)

    models = df_opt["Model"].tolist()
    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(11, 5.5))
    b1 = plt.bar(x - width/2, df_opt["Baseline_Fit_Time_Sec"], width, label="Baseline Fit Time (5-Fold Total)", color="#7f8c8d")
    b2 = plt.bar(x + width/2, df_opt["Optimized_Fit_Time_Sec"], width, label="Optimized Fit Time (5-Fold Total)", color="#e67e22")

    plt.yscale("log")
    plt.title("5-Fold Cross-Validation Training Time Comparison (Log Scale)", fontweight="bold", fontsize=13.5)
    plt.xlabel("Machine Learning Algorithm", fontweight="bold")
    plt.ylabel("Total 5-Fold Training Time in Seconds (log scale)", fontweight="bold")
    plt.xticks(x, models, rotation=15, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(frameon=True, facecolor="white")

    for bar in b1:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h * 1.12, f"{h:.2f}s", ha="center", fontsize=8.5)
    for bar in b2:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h * 1.12, f"{h:.2f}s", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(graphs_dir / "training_time_comparison.png", dpi=300)
    plt.close()


def plot_feature_ablation(out_dir: Path, graphs_dir: Path):
    """Graph 8: Feature Engineering Ablation Comparison."""
    df_ab = pd.read_csv(out_dir / "feature_ablation_results.csv")
    classifier_name = df_ab["Classifier"].iloc[0]

    x = np.arange(len(df_ab))
    width = 0.25

    plt.figure(figsize=(12, 6))
    b1 = plt.bar(x - width, df_ab["Accuracy_Mean"], width, yerr=df_ab["Accuracy_Std"], capsize=3, label="Accuracy", color="#3498db")
    b2 = plt.bar(x, df_ab["F1_Macro_Mean"], width, yerr=df_ab["F1_Macro_Std"], capsize=3, label="Macro F1-Score", color="#2ecc71")
    b3 = plt.bar(x + width, df_ab["F1_Weighted_Mean"], width, yerr=df_ab["F1_Weighted_Std"], capsize=3, label="Weighted F1-Score", color="#9b59b6")

    labels = [f"{r['Feature_Set']}\n({r['Num_Features']} features)" for _, r in df_ab.iterrows()]
    plt.xticks(x, labels, fontsize=9.5)
    plt.ylim(0.75, 1.01)
    plt.title(f"Feature Engineering Ablation Study (5-Fold CV using {classifier_name})", fontweight="bold", fontsize=13.5)
    plt.ylabel("Score (0.0 - 1.0)", fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(frameon=True, facecolor="white")

    for bar, sd in zip(b2, df_ab["F1_Macro_Std"]):
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h + sd + 0.006, f"{h:.4f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(graphs_dir / "feature_ablation_comparison.png", dpi=300)
    plt.close()


def plot_final_test_evaluation(out_dir: Path, graphs_dir: Path):
    """Graph 9 & 10: Final Confusion Matrix and Per-Class Performance on Test Set."""
    with open(out_dir / "configurations" / "final_test_details.json", "r", encoding="utf-8") as f:
        details = json.load(f)

    classes = details["classes"]
    cm = np.array(details["confusion_matrix"])
    rep = details["classification_report"]
    best_model = details["best_model"]
    acc = rep["accuracy"]

    # Graph 9: Confusion Matrix
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes,
                cbar_kws={"label": "Test Image Count"}, linewidths=0.6)
    plt.title(f"Independent Test Set Confusion Matrix\n{best_model} (Optimized) — Accuracy: {acc*100:.2f}%", fontweight="bold", pad=12)
    plt.xlabel("Predicted Pose Class", fontweight="bold")
    plt.ylabel("Ground Truth Pose Class", fontweight="bold")
    plt.tight_layout()
    plt.savefig(graphs_dir / "final_confusion_matrix.png", dpi=300)
    plt.close()

    # Graph 10: Per-Class Performance
    prec = [rep[c]["precision"] for c in classes]
    rec = [rep[c]["recall"] for c in classes]
    f1 = [rep[c]["f1-score"] for c in classes]
    sup = [int(rep[c]["support"]) for c in classes]

    x = np.arange(len(classes))
    width = 0.25
    plt.figure(figsize=(10.5, 5.5))
    plt.bar(x - width, prec, width, label="Precision", color="#3498db")
    plt.bar(x, rec, width, label="Recall", color="#2ecc71")
    b_f1 = plt.bar(x + width, f1, width, label="F1-Score", color="#e74c3c")

    plt.title(f"Per-Class Test Set Performance ({best_model} Optimized, N={sum(sup)})", fontweight="bold", fontsize=13)
    plt.xlabel("Yoga Pose Class", fontweight="bold")
    plt.ylabel("Score (0.0 - 1.0)", fontweight="bold")
    plt.xticks(x, [f"{c}\n(N={s})" for c, s in zip(classes, sup)])
    plt.ylim(0.85, 1.03)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", loc="lower right")

    for bar in b_f1:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(graphs_dir / "per_class_performance.png", dpi=300)
    plt.close()


def main():
    set_academic_style()
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "results" / "parameter_experiment"
    graphs_dir = out_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    print("Generating all 10 experimental graphs...")
    plot_random_forest(out_dir, graphs_dir)
    plot_svm(out_dir, graphs_dir)
    plot_knn(out_dir, graphs_dir)
    plot_gradient_boosting(out_dir, graphs_dir)
    plot_baseline_vs_optimized(out_dir, graphs_dir)
    plot_cross_validation_comparison(out_dir, graphs_dir)
    plot_training_time_comparison(out_dir, graphs_dir)
    plot_feature_ablation(out_dir, graphs_dir)
    plot_final_test_evaluation(out_dir, graphs_dir)

    generated = sorted(graphs_dir.glob("*.png"))
    print(f"Successfully generated {len(generated)} graphs in {graphs_dir}:")
    for g in generated:
        print(f"  - {g.name}")


if __name__ == "__main__":
    main()
