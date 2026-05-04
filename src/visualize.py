"""Generate all required figures from experiment results."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

RESULTS_DIR = Path("/workspaces/topo-drift-llm-embed-d452/results")
FIGURES_DIR = Path("/workspaces/topo-drift-llm-embed-d452/figures")
FIGURES_DIR.mkdir(exist_ok=True)

# Method display names
METHOD_NAMES = {
    "centroid_shift": "Centroid Shift",
    "covariance_shift": "Covariance Shift",
    "mmd_rbf": "MMD (RBF)",
    "energy_distance": "Energy Distance",
    "knn_distance": "kNN Distance",
    "c2st": "C2ST (LR)",
    "pers_entropy_h0": "Pers. Entropy H0",
    "pers_entropy_h1": "Pers. Entropy H1",
    "wasserstein_h0": "Wasserstein H0",
    "wasserstein_h1": "Wasserstein H1",
    "betti_curve_h0": "Betti Curve H0",
    "betti_curve_h1": "Betti Curve H1",
    "pers_landscape_h1": "Pers. Landscape H1",
    "phd_h0": "PHD H0",
}

DRIFT_NAMES = {
    "no_drift": "No Drift",
    "abrupt_topic": "Abrupt Topic",
    "gradual_topic": "Gradual Topic",
    "domain_shift": "Domain Shift",
    "subtopic_reweight": "Subtopic Reweight",
    "style_perturb": "Style Perturb",
    "geo_reorg": "Geo. Reorg",
}

# Color coding
CLASSICAL = ["centroid_shift", "covariance_shift", "mmd_rbf", "energy_distance",
             "knn_distance", "c2st"]
TDA = ["pers_entropy_h0", "pers_entropy_h1", "wasserstein_h0", "wasserstein_h1",
       "betti_curve_h0", "betti_curve_h1", "pers_landscape_h1", "phd_h0"]


def load_data():
    """Load main results."""
    df = pd.read_csv(RESULTS_DIR / "main_results.csv")
    return df


def fig1_auc_heatmap(df):
    """AUC heatmap: method (rows) x drift_type (cols), separate panel per dataset/model."""
    configs = df.groupby(["dataset", "model"]).size().reset_index()
    n_configs = len(configs)
    fig, axes = plt.subplots(1, n_configs, figsize=(6 * n_configs, 10))
    if n_configs == 1:
        axes = [axes]

    drift_cols = [d for d in DRIFT_NAMES if d != "no_drift"]
    all_methods = CLASSICAL + TDA

    for idx, (_, row) in enumerate(configs.iterrows()):
        ds, mdl = row["dataset"], row["model"]
        sub = df[(df["dataset"] == ds) & (df["model"] == mdl)]

        # Aggregate across seeds
        pivot_data = sub.groupby(["method", "drift_type"])["auc"].mean().reset_index()
        pivot = pivot_data.pivot(index="method", columns="drift_type", values="auc")

        # Reorder
        methods_present = [m for m in all_methods if m in pivot.index]
        cols_present = [c for c in drift_cols if c in pivot.columns]
        pivot = pivot.loc[methods_present, cols_present]

        # Rename for display
        pivot.index = [METHOD_NAMES.get(m, m) for m in pivot.index]
        pivot.columns = [DRIFT_NAMES.get(c, c) for c in pivot.columns]

        ax = axes[idx]
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0.3, vmax=1.0,
                    ax=ax, cbar_kws={"label": "AUC"})
        ax.set_title(f"{ds} / {mdl}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Method" if idx == 0 else "")
        ax.set_xlabel("Drift Type")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_auc_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig1_auc_heatmap.png")


def fig2_ablation_plots(df_ablation=None):
    """Ablation: AUC vs window_size, subsample_size, pca_dim."""
    if df_ablation is None:
        try:
            df_ablation = pd.read_csv(RESULTS_DIR / "ablation_results.csv")
        except FileNotFoundError:
            print("No ablation results found, skipping fig2")
            return

    # Select a few representative methods
    rep_methods = ["mmd_rbf", "energy_distance", "wasserstein_h1", "pers_landscape_h1"]
    drift_type = "subtopic_reweight"

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for method in rep_methods:
        is_tda = method in TDA
        linestyle = "-" if is_tda else "--"
        label = METHOD_NAMES.get(method, method)

        # Window size ablation
        sub = df_ablation[(df_ablation["method"] == method) &
                          (df_ablation["drift_type"] == drift_type) &
                          (df_ablation["subsample_size"] == 100) &
                          (df_ablation["pca_dim"] == 50)]
        if len(sub) > 0:
            grouped = sub.groupby("window_size")["auc"].agg(["mean", "std"])
            axes[0].errorbar(grouped.index, grouped["mean"], yerr=grouped["std"],
                            label=label, linestyle=linestyle, marker="o", capsize=3)

        # Subsample size ablation
        sub = df_ablation[(df_ablation["method"] == method) &
                          (df_ablation["drift_type"] == drift_type) &
                          (df_ablation["window_size"] == 100) &
                          (df_ablation["pca_dim"] == 50)]
        if len(sub) > 0 and is_tda:
            grouped = sub.groupby("subsample_size")["auc"].agg(["mean", "std"])
            axes[1].errorbar(grouped.index, grouped["mean"], yerr=grouped["std"],
                            label=label, linestyle=linestyle, marker="o", capsize=3)

        # PCA dim ablation
        sub = df_ablation[(df_ablation["method"] == method) &
                          (df_ablation["drift_type"] == drift_type) &
                          (df_ablation["window_size"] == 100) &
                          (df_ablation["subsample_size"] == 100)]
        if len(sub) > 0 and is_tda:
            sub_num = sub[sub["pca_dim"] != "raw"].copy()
            sub_num["pca_dim"] = sub_num["pca_dim"].astype(int)
            grouped = sub_num.groupby("pca_dim")["auc"].agg(["mean", "std"])
            axes[2].errorbar(grouped.index, grouped["mean"], yerr=grouped["std"],
                            label=label, linestyle=linestyle, marker="o", capsize=3)

    axes[0].set_xlabel("Window Size"); axes[0].set_ylabel("AUC")
    axes[0].set_title("AUC vs Window Size"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Subsample Size"); axes[1].set_ylabel("AUC")
    axes[1].set_title("AUC vs Subsample Size (TDA only)"); axes[1].legend(fontsize=8)
    axes[2].set_xlabel("PCA Dimensions"); axes[2].set_ylabel("AUC")
    axes[2].set_title("AUC vs PCA Dims (TDA only)"); axes[2].legend(fontsize=8)

    for ax in axes:
        ax.set_ylim(0.3, 1.05)
        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_ablation.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig2_ablation.png")


def fig3_runtime_breakdown(df):
    """Runtime breakdown: stacked bar chart for TDA methods."""
    tda_sub = df[df["method"].isin(TDA)]
    if len(tda_sub) == 0:
        print("No TDA results, skipping fig3")
        return

    agg = tda_sub.groupby("method").agg(
        diagram_ms=("runtime_diagram_ms", "mean"),
        feature_ms=("runtime_feature_ms", "mean"),
    ).reset_index()

    agg["method_name"] = agg["method"].map(METHOD_NAMES)
    agg = agg.sort_values("method")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(agg))
    bars1 = ax.bar(x, agg["diagram_ms"], label="Diagram Computation", color="#2196F3")
    bars2 = ax.bar(x, agg["feature_ms"], bottom=agg["diagram_ms"],
                   label="Feature Extraction", color="#FF9800")

    ax.set_xticks(x)
    ax.set_xticklabels(agg["method_name"], rotation=45, ha="right")
    ax.set_ylabel("Runtime (ms per window)")
    ax.set_title("TDA Method Runtime Breakdown")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_runtime_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig3_runtime_breakdown.png")


def fig4_fpr_calibration(df):
    """FPR calibration: target (5%) vs realized FPR per method."""
    # Use no-drift data
    no_drift = df[df["drift_type"] == "no_drift"]
    if len(no_drift) == 0:
        # Use all scenarios' FPR
        no_drift = df

    agg = no_drift.groupby("method")["fpr_realized"].agg(["mean", "std"]).reset_index()
    agg["method_name"] = agg["method"].map(METHOD_NAMES)
    agg = agg.sort_values("method")

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(agg))
    ax.bar(x, agg["mean"], yerr=agg["std"], color=["#2196F3" if m in CLASSICAL else "#4CAF50"
                                                      for m in agg["method"]],
           capsize=3, alpha=0.8)
    ax.axhline(0.05, color="red", linestyle="--", label="Target FPR (5%)", linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(agg["method_name"], rotation=45, ha="right")
    ax.set_ylabel("Realized FPR")
    ax.set_title("FPR Calibration: Target (5%) vs Realized")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_fpr_calibration.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig4_fpr_calibration.png")


def fig5_detection_delay(df):
    """Detection delay box plots by method."""
    drift_only = df[(df["drift_type"] != "no_drift") & (df["detection_delay"] >= 0)]
    if len(drift_only) == 0:
        print("No detection delay data, skipping fig5")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    methods_order = CLASSICAL + TDA
    methods_present = [m for m in methods_order if m in drift_only["method"].unique()]
    data_to_plot = [drift_only[drift_only["method"] == m]["detection_delay"].values
                    for m in methods_present]
    labels = [METHOD_NAMES.get(m, m) for m in methods_present]
    colors = ["#2196F3" if m in CLASSICAL else "#4CAF50" for m in methods_present]

    bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Detection Delay (windows)")
    ax.set_title("Detection Delay by Method (lower is better)")
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_detection_delay.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig5_detection_delay.png")


def fig6_synthetic_auc_bars(df):
    """Synthetic/centroid-preserving experiments: AUC with error bars + p-values."""
    cp_drifts = ["subtopic_reweight", "style_perturb", "geo_reorg"]
    sub = df[df["drift_type"].isin(cp_drifts)]
    if len(sub) == 0:
        print("No centroid-preserving results, skipping fig6")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    methods_order = CLASSICAL + TDA

    for idx, drift in enumerate(cp_drifts):
        ax = axes[idx]
        drift_sub = sub[sub["drift_type"] == drift]
        agg = drift_sub.groupby("method")["auc"].agg(["mean", "std"]).reset_index()
        methods_present = [m for m in methods_order if m in agg["method"].values]
        agg = agg.set_index("method").loc[methods_present].reset_index()

        colors = ["#2196F3" if m in CLASSICAL else "#4CAF50" for m in agg["method"]]
        x = range(len(agg))
        ax.bar(x, agg["mean"], yerr=agg["std"], color=colors, capsize=3, alpha=0.8)
        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_NAMES.get(m, m) for m in agg["method"]],
                           rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("AUC")
        ax.set_title(DRIFT_NAMES.get(drift, drift), fontweight="bold")
        ax.set_ylim(0.2, 1.05)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_centroid_preserving_auc.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig6_centroid_preserving_auc.png")


def fig7_seed_variance(df):
    """Per-seed variance: box plots of AUC across seeds by method."""
    drift_only = df[df["drift_type"] != "no_drift"]
    if len(drift_only) == 0:
        print("No drift results, skipping fig7")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    methods_order = CLASSICAL + TDA
    methods_present = [m for m in methods_order if m in drift_only["method"].unique()]

    # Mean AUC per seed per method (across drift types, datasets, models)
    grouped = drift_only.groupby(["method", "seed"])["auc"].mean().reset_index()
    data_to_plot = [grouped[grouped["method"] == m]["auc"].values
                    for m in methods_present]
    labels = [METHOD_NAMES.get(m, m) for m in methods_present]
    colors = ["#2196F3" if m in CLASSICAL else "#4CAF50" for m in methods_present]

    bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Mean AUC across drift types")
    ax.set_title("Per-Seed Variance (blue=classical, green=TDA)")
    ax.tick_params(axis='x', rotation=45)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig7_seed_variance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved fig7_seed_variance.png")


def generate_all_figures():
    """Generate all required figures."""
    print("Loading results...")
    df = load_data()
    print(f"Loaded {len(df)} result rows")

    print("\nGenerating figures...")
    fig1_auc_heatmap(df)
    fig2_ablation_plots()
    fig3_runtime_breakdown(df)
    fig4_fpr_calibration(df)
    fig5_detection_delay(df)
    fig6_synthetic_auc_bars(df)
    fig7_seed_variance(df)

    print(f"\nAll figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()
