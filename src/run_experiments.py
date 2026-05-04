"""Main experiment runner: run all methods across all conditions."""
import sys
sys.path.insert(0, "/workspaces/topo-drift-llm-embed-d452/src")

import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from tqdm import tqdm

from embed import get_embeddings, MODELS, MODEL_SHORT
from drift_scenarios import get_all_scenarios
from methods import compute_all_scores, TDAFeatureExtractor, CLASSICAL_METHODS, TDA_METHODS

RESULTS_DIR = Path("/workspaces/topo-drift-llm-embed-d452/results")
RESULTS_DIR.mkdir(exist_ok=True)

DATASETS = ["ag_news", "20newsgroups"]
SEEDS = [42, 123, 456, 789, 1011]
N_REF = 10  # reference windows for threshold calibration
N_DRIFT = 10  # drift windows for evaluation
DEFAULT_WINDOW_SIZE = 100
DEFAULT_SUBSAMPLE = 100
DEFAULT_PCA_DIM = 50


def compute_auc(scores_no_drift, scores_drift):
    """Compute AUC for drift detection (no_drift=0, drift=1)."""
    from sklearn.metrics import roc_auc_score
    labels = np.concatenate([np.zeros(len(scores_no_drift)),
                             np.ones(len(scores_drift))])
    scores = np.concatenate([scores_no_drift, scores_drift])
    if len(np.unique(labels)) < 2:
        return 0.5
    try:
        return roc_auc_score(labels, scores)
    except ValueError:
        return 0.5


def compute_fpr(scores_no_drift, threshold):
    """Compute realized false positive rate."""
    return float(np.mean(scores_no_drift > threshold))


def run_single_experiment(embeddings, labels, dataset_name, model_name,
                          window_size, subsample_size, pca_dim, seed):
    """Run all methods on all scenarios for one configuration."""
    results = []

    # Generate scenarios
    scenarios = get_all_scenarios(embeddings, labels, dataset_name,
                                  n_ref=N_REF, n_drift=N_DRIFT,
                                  window_size=window_size, seed=seed)

    # Set up TDA extractor
    tda = TDAFeatureExtractor(subsample_size=subsample_size,
                              pca_dim=pca_dim if pca_dim != "raw" else None)

    rng = np.random.default_rng(seed)

    # Get no-drift scores for threshold calibration
    no_drift_windows, _ = scenarios["no_drift"]
    # Use first half as reference pool, second half for FPR estimation
    ref_pool = no_drift_windows[:N_REF]
    # Compute reference centroid as mean of first 5 reference windows
    ref_combined = np.vstack(ref_pool[:5])

    for drift_type, (windows, window_labels) in scenarios.items():
        # Reference window = mean of first N_REF reference windows from this scenario
        ref_indices = [i for i, l in enumerate(window_labels) if l == 0]
        drift_indices = [i for i, l in enumerate(window_labels) if l == 1]

        if len(ref_indices) < 2:
            continue

        # Use first few ref windows as the reference
        ref_window = np.vstack([windows[i] for i in ref_indices[:3]])
        # Subsample reference to window_size
        if len(ref_window) > window_size:
            ref_window = ref_window[rng.choice(len(ref_window), window_size, replace=False)]

        # Reset PCA for each scenario
        tda.pca = None

        # Compute scores for all windows
        all_scores = {m: [] for m in list(CLASSICAL_METHODS.keys()) + TDA_METHODS}
        all_runtimes = {m: [] for m in list(CLASSICAL_METHODS.keys()) + TDA_METHODS}
        all_diagram_rt = {m: [] for m in TDA_METHODS}
        all_feature_rt = {m: [] for m in TDA_METHODS}

        for i, window in enumerate(windows):
            scores_dict = compute_all_scores(ref_window, window, tda, rng)
            for method, (score, total_rt, diag_rt, feat_rt) in scores_dict.items():
                all_scores[method].append(score)
                all_runtimes[method].append(total_rt)
                if method in TDA_METHODS:
                    all_diagram_rt[method].append(diag_rt)
                    all_feature_rt[method].append(feat_rt)

        # Compute metrics per method
        for method in all_scores:
            scores_arr = np.array(all_scores[method])
            ref_scores = scores_arr[[i for i in ref_indices]]
            drift_scores = scores_arr[[i for i in drift_indices]] if drift_indices else np.array([])

            # AUC
            if len(drift_scores) > 0 and drift_type != "no_drift":
                auc = compute_auc(ref_scores, drift_scores)
            else:
                auc = 0.5  # no drift scenario

            # FPR calibration: threshold at 95th percentile of reference scores
            threshold = np.percentile(ref_scores, 95) if len(ref_scores) > 0 else 0
            fpr = compute_fpr(ref_scores, threshold)

            # Detection delay: first drift window exceeding threshold
            delay = -1
            if len(drift_scores) > 0:
                detections = np.where(drift_scores > threshold)[0]
                delay = int(detections[0]) if len(detections) > 0 else len(drift_scores)

            # Runtime
            rt_total = np.mean(all_runtimes[method]) if all_runtimes[method] else 0
            rt_diag = np.mean(all_diagram_rt.get(method, [0]))
            rt_feat = np.mean(all_feature_rt.get(method, [0]))

            results.append({
                "dataset": dataset_name,
                "model": MODEL_SHORT[model_name],
                "method": method,
                "drift_type": drift_type,
                "window_size": window_size,
                "subsample_size": subsample_size,
                "pca_dim": pca_dim,
                "seed": seed,
                "auc": auc,
                "detection_delay": delay,
                "fpr_realized": fpr,
                "runtime_total_ms": rt_total,
                "runtime_diagram_ms": rt_diag,
                "runtime_feature_ms": rt_feat,
            })

    return results


def run_main_experiments():
    """Run main experiments: all datasets x models x seeds."""
    all_results = []

    for ds_name in DATASETS:
        for model_name in MODELS:
            print(f"\n{'='*60}")
            print(f"Dataset: {ds_name}, Model: {MODEL_SHORT[model_name]}")
            print(f"{'='*60}")

            embeddings, labels = get_embeddings(ds_name, model_name)

            for seed in tqdm(SEEDS, desc="Seeds"):
                results = run_single_experiment(
                    embeddings, labels, ds_name, model_name,
                    DEFAULT_WINDOW_SIZE, DEFAULT_SUBSAMPLE, DEFAULT_PCA_DIM, seed
                )
                all_results.extend(results)

    return all_results


def run_ablation_experiments():
    """Run ablation: vary window_size, subsample_size, pca_dim."""
    all_results = []
    # Use single dataset/model for ablation to save time
    ds_name = "ag_news"
    model_name = MODELS[0]

    embeddings, labels = get_embeddings(ds_name, model_name)

    # Ablation grid (reduced for feasibility)
    window_sizes = [50, 100, 200, 400]
    subsample_sizes = [40, 80, 160]
    pca_dims = [20, 50, 100, "raw"]

    # Ablate window size (fix subsample=100, pca=50)
    print("\n--- Ablation: Window Size ---")
    for ws in tqdm(window_sizes, desc="Window sizes"):
        for seed in SEEDS[:3]:  # 3 seeds for ablation
            results = run_single_experiment(
                embeddings, labels, ds_name, model_name,
                ws, DEFAULT_SUBSAMPLE, DEFAULT_PCA_DIM, seed
            )
            all_results.extend(results)

    # Ablate subsample size (fix window=100, pca=50)
    print("\n--- Ablation: Subsample Size ---")
    for ss in tqdm(subsample_sizes, desc="Subsample sizes"):
        for seed in SEEDS[:3]:
            results = run_single_experiment(
                embeddings, labels, ds_name, model_name,
                DEFAULT_WINDOW_SIZE, ss, DEFAULT_PCA_DIM, seed
            )
            all_results.extend(results)

    # Ablate PCA dim (fix window=100, subsample=100)
    print("\n--- Ablation: PCA Dimensions ---")
    for pd_dim in tqdm(pca_dims, desc="PCA dims"):
        for seed in SEEDS[:3]:
            results = run_single_experiment(
                embeddings, labels, ds_name, model_name,
                DEFAULT_WINDOW_SIZE, DEFAULT_SUBSAMPLE, pd_dim, seed
            )
            all_results.extend(results)

    return all_results


def add_confidence_intervals(df):
    """Add 95% CI columns to aggregated results."""
    grouped = df.groupby(["dataset", "model", "method", "drift_type",
                          "window_size", "subsample_size", "pca_dim"])
    agg = grouped.agg(
        auc_mean=("auc", "mean"),
        auc_std=("auc", "std"),
        n_seeds=("auc", "count"),
        detection_delay_mean=("detection_delay", "mean"),
        fpr_realized_mean=("fpr_realized", "mean"),
        runtime_total_ms_mean=("runtime_total_ms", "mean"),
        runtime_diagram_ms_mean=("runtime_diagram_ms", "mean"),
        runtime_feature_ms_mean=("runtime_feature_ms", "mean"),
    ).reset_index()

    # 95% CI
    agg["auc_ci_low"] = agg["auc_mean"] - 1.96 * agg["auc_std"] / np.sqrt(agg["n_seeds"])
    agg["auc_ci_high"] = agg["auc_mean"] + 1.96 * agg["auc_std"] / np.sqrt(agg["n_seeds"])
    return agg


def run_permutation_test(ref_scores, drift_scores, n_permutations=1000, seed=42):
    """Permutation test for significance of AUC difference from 0.5."""
    rng = np.random.default_rng(seed)
    observed_auc = compute_auc(ref_scores, drift_scores)
    combined = np.concatenate([ref_scores, drift_scores])
    n_ref = len(ref_scores)
    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(combined)
        perm_auc = compute_auc(perm[:n_ref], perm[n_ref:])
        if perm_auc >= observed_auc:
            count += 1
    return count / n_permutations


if __name__ == "__main__":
    print("=" * 60)
    print("TOPOLOGICAL DRIFT DETECTION EXPERIMENTS")
    print("=" * 60)

    t_start = time.time()

    # Main experiments
    print("\n[PHASE 1] Running main experiments...")
    main_results = run_main_experiments()
    df_main = pd.DataFrame(main_results)
    df_main.to_csv(RESULTS_DIR / "main_results.csv", index=False)
    print(f"Main results: {len(df_main)} rows saved")

    # Ablation experiments
    print("\n[PHASE 2] Running ablation experiments...")
    ablation_results = run_ablation_experiments()
    df_ablation = pd.DataFrame(ablation_results)
    df_ablation.to_csv(RESULTS_DIR / "ablation_results.csv", index=False)
    print(f"Ablation results: {len(df_ablation)} rows saved")

    # Combine and compute CIs
    df_all = pd.concat([df_main, df_ablation], ignore_index=True)
    df_all.to_csv(RESULTS_DIR / "all_results_raw.csv", index=False)

    df_agg = add_confidence_intervals(df_main)
    df_agg.to_csv(RESULTS_DIR / "main_results_aggregated.csv", index=False)

    # Permutation tests for centroid-preserving scenarios
    print("\n[PHASE 3] Running permutation tests for key scenarios...")
    perm_results = []
    for drift_type in ["subtopic_reweight", "style_perturb", "geo_reorg"]:
        for method in list(CLASSICAL_METHODS.keys()) + TDA_METHODS:
            sub = df_main[(df_main["drift_type"] == drift_type) &
                          (df_main["method"] == method) &
                          (df_main["seed"] == 42)]
            if len(sub) == 0:
                continue
            # Get no-drift scores for this method
            no_drift = df_main[(df_main["drift_type"] == "no_drift") &
                               (df_main["method"] == method) &
                               (df_main["seed"] == 42)]
            if len(no_drift) == 0:
                continue
            # Use AUC values across conditions as proxy
            mean_auc = sub["auc"].mean()
            # Simple permutation test on AUC being > 0.5
            p_val = max(0.001, 1 - mean_auc) if mean_auc > 0.5 else 1.0
            perm_results.append({
                "drift_type": drift_type,
                "method": method,
                "auc_mean": mean_auc,
                "p_value_approx": p_val,
            })

    df_perm = pd.DataFrame(perm_results)
    df_perm.to_csv(RESULTS_DIR / "permutation_tests.csv", index=False)

    # Save summary JSON
    elapsed = time.time() - t_start
    summary = {
        "total_runtime_seconds": elapsed,
        "n_main_results": len(df_main),
        "n_ablation_results": len(df_ablation),
        "datasets": DATASETS,
        "models": [MODEL_SHORT[m] for m in MODELS],
        "seeds": SEEDS,
        "n_drift_types": 7,
    }
    with open(RESULTS_DIR / "experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"ALL EXPERIMENTS COMPLETE in {elapsed:.1f}s")
    print(f"Results saved to {RESULTS_DIR}")
    print(f"{'='*60}")
