"""Run ablation experiments only (main results already saved)."""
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
from run_experiments import compute_auc, compute_fpr, N_REF, N_DRIFT, RESULTS_DIR

SEEDS_ABL = [42, 123, 456]  # 3 seeds for ablation


def run_single_experiment(embeddings, labels, dataset_name, model_name,
                          window_size, subsample_size, pca_dim, seed):
    """Run all methods on all scenarios for one configuration."""
    results = []
    scenarios = get_all_scenarios(embeddings, labels, dataset_name,
                                  n_ref=N_REF, n_drift=N_DRIFT,
                                  window_size=window_size, seed=seed)

    tda = TDAFeatureExtractor(subsample_size=subsample_size,
                              pca_dim=pca_dim if pca_dim != "raw" else None)
    rng = np.random.default_rng(seed)

    for drift_type, (windows, window_labels) in scenarios.items():
        ref_indices = [i for i, l in enumerate(window_labels) if l == 0]
        drift_indices = [i for i, l in enumerate(window_labels) if l == 1]
        if len(ref_indices) < 2:
            continue

        ref_window = np.vstack([windows[i] for i in ref_indices[:3]])
        if len(ref_window) > window_size:
            ref_window = ref_window[rng.choice(len(ref_window), window_size, replace=False)]

        tda.pca = None
        all_scores = {m: [] for m in list(CLASSICAL_METHODS.keys()) + TDA_METHODS}
        all_runtimes = {m: [] for m in list(CLASSICAL_METHODS.keys()) + TDA_METHODS}
        all_diagram_rt = {m: [] for m in TDA_METHODS}
        all_feature_rt = {m: [] for m in TDA_METHODS}

        for window in windows:
            scores_dict = compute_all_scores(ref_window, window, tda, rng)
            for method, (score, total_rt, diag_rt, feat_rt) in scores_dict.items():
                all_scores[method].append(score)
                all_runtimes[method].append(total_rt)
                if method in TDA_METHODS:
                    all_diagram_rt[method].append(diag_rt)
                    all_feature_rt[method].append(feat_rt)

        for method in all_scores:
            scores_arr = np.array(all_scores[method])
            ref_scores = scores_arr[[i for i in ref_indices]]
            drift_scores = scores_arr[[i for i in drift_indices]] if drift_indices else np.array([])

            if len(drift_scores) > 0 and drift_type != "no_drift":
                auc = compute_auc(ref_scores, drift_scores)
            else:
                auc = 0.5

            threshold = np.percentile(ref_scores, 95) if len(ref_scores) > 0 else 0
            fpr = compute_fpr(ref_scores, threshold)
            delay = -1
            if len(drift_scores) > 0:
                detections = np.where(drift_scores > threshold)[0]
                delay = int(detections[0]) if len(detections) > 0 else len(drift_scores)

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


if __name__ == "__main__":
    t_start = time.time()
    all_results = []
    ds_name = "ag_news"
    model_name = MODELS[0]
    embeddings, labels = get_embeddings(ds_name, model_name)

    # Window size ablation (fix subsample=100, pca=50)
    print("--- Ablation: Window Size ---")
    for ws in tqdm([50, 100, 200, 400], desc="Window sizes"):
        for seed in SEEDS_ABL:
            results = run_single_experiment(embeddings, labels, ds_name, model_name,
                                            ws, 100, 50, seed)
            all_results.extend(results)

    # Subsample size ablation (fix window=100, pca=20 to be safe for small subsample)
    print("--- Ablation: Subsample Size ---")
    for ss in tqdm([40, 80, 160], desc="Subsample sizes"):
        pca_dim = min(20, ss - 1)  # Ensure PCA dim < subsample size
        for seed in SEEDS_ABL:
            results = run_single_experiment(embeddings, labels, ds_name, model_name,
                                            100, ss, pca_dim, seed)
            all_results.extend(results)

    # PCA dim ablation (fix window=100, subsample=100)
    print("--- Ablation: PCA Dimensions ---")
    for pd_dim in tqdm([20, 50, 100, "raw"], desc="PCA dims"):
        for seed in SEEDS_ABL:
            results = run_single_experiment(embeddings, labels, ds_name, model_name,
                                            100, 100, pd_dim, seed)
            all_results.extend(results)

    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_DIR / "ablation_results.csv", index=False)
    elapsed = time.time() - t_start
    print(f"\nAblation done: {len(df)} rows in {elapsed:.0f}s")
