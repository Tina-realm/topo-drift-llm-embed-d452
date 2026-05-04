"""Drift detection methods: classical baselines and TDA methods."""
import numpy as np
import time
from scipy.spatial.distance import cdist
from scipy.stats import energy_distance as scipy_energy_distance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA


# ============================================================================
# CLASSICAL BASELINES
# ============================================================================

def centroid_shift(ref_window, test_window):
    """L2 distance between window centroids."""
    return float(np.linalg.norm(ref_window.mean(0) - test_window.mean(0)))


def covariance_shift(ref_window, test_window):
    """Frobenius norm of covariance difference."""
    cov_ref = np.cov(ref_window, rowvar=False)
    cov_test = np.cov(test_window, rowvar=False)
    return float(np.linalg.norm(cov_ref - cov_test, 'fro'))


def mmd_rbf(ref_window, test_window, bandwidth=None):
    """Maximum Mean Discrepancy with RBF kernel (median heuristic bandwidth)."""
    combined = np.vstack([ref_window, test_window])
    if bandwidth is None:
        # Median heuristic
        dists = cdist(combined, combined, 'sqeuclidean')
        bandwidth = np.median(dists[dists > 0])
        if bandwidth == 0:
            bandwidth = 1.0

    n = len(ref_window)
    m = len(test_window)

    K_xx = np.exp(-cdist(ref_window, ref_window, 'sqeuclidean') / bandwidth)
    K_yy = np.exp(-cdist(test_window, test_window, 'sqeuclidean') / bandwidth)
    K_xy = np.exp(-cdist(ref_window, test_window, 'sqeuclidean') / bandwidth)

    mmd = (K_xx.sum() / (n * n) + K_yy.sum() / (m * m) - 2 * K_xy.sum() / (n * m))
    return float(max(0, mmd))


def energy_distance(ref_window, test_window):
    """Energy distance between two samples (multivariate)."""
    n, m = len(ref_window), len(test_window)
    # Use pairwise distances
    d_xy = cdist(ref_window, test_window, 'euclidean').mean()
    d_xx = cdist(ref_window, ref_window, 'euclidean').mean()
    d_yy = cdist(test_window, test_window, 'euclidean').mean()
    return float(2 * d_xy - d_xx - d_yy)


def knn_distance(ref_window, test_window, k=5):
    """Mean k-NN distance shift."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k).fit(ref_window)
    dists_ref, _ = nn.kneighbors(ref_window)
    dists_test, _ = nn.kneighbors(test_window)
    return float(np.abs(dists_test.mean() - dists_ref.mean()))


def classifier_two_sample(ref_window, test_window):
    """Classifier two-sample test: logistic regression AUC as drift score."""
    n, m = len(ref_window), len(test_window)
    X = np.vstack([ref_window, test_window])
    y = np.concatenate([np.zeros(n), np.ones(m)])

    clf = LogisticRegression(max_iter=200, solver='lbfgs', C=1.0)
    try:
        scores = cross_val_score(clf, X, y, cv=3, scoring='roc_auc')
        # AUC of 0.5 means no drift, higher means drift
        return float(scores.mean() - 0.5)  # shift so 0 = no drift
    except Exception:
        return 0.0


# ============================================================================
# TDA METHODS
# ============================================================================

def _compute_persistence(point_cloud, maxdim=1):
    """Compute persistence diagrams using ripser."""
    import ripser
    result = ripser.ripser(point_cloud, maxdim=maxdim)
    return result['dgms']


def _persistence_entropy(dgm):
    """Compute persistence entropy of a diagram."""
    lifetimes = dgm[:, 1] - dgm[:, 0]
    lifetimes = lifetimes[np.isfinite(lifetimes)]
    lifetimes = lifetimes[lifetimes > 0]
    if len(lifetimes) == 0:
        return 0.0
    total = lifetimes.sum()
    if total == 0:
        return 0.0
    probs = lifetimes / total
    return float(-np.sum(probs * np.log(probs + 1e-10)))


def _wasserstein_distance(dgm1, dgm2):
    """Wasserstein-1 distance between persistence diagrams."""
    from persim import wasserstein
    # Filter out infinite bars
    dgm1_f = dgm1[np.isfinite(dgm1).all(axis=1)]
    dgm2_f = dgm2[np.isfinite(dgm2).all(axis=1)]
    if len(dgm1_f) == 0 and len(dgm2_f) == 0:
        return 0.0
    return float(wasserstein(dgm1_f, dgm2_f))


def _betti_curve(dgm, n_bins=50, max_val=None):
    """Compute Betti curve from persistence diagram."""
    dgm_f = dgm[np.isfinite(dgm).all(axis=1)]
    if len(dgm_f) == 0:
        return np.zeros(n_bins)
    if max_val is None:
        max_val = dgm_f[:, 1].max()
    if max_val == 0:
        return np.zeros(n_bins)
    thresholds = np.linspace(0, max_val, n_bins)
    curve = np.zeros(n_bins)
    for i, t in enumerate(thresholds):
        curve[i] = np.sum((dgm_f[:, 0] <= t) & (dgm_f[:, 1] > t))
    return curve


def _persistence_landscape(dgm, n_landscapes=3, n_bins=50, max_val=None):
    """Compute persistence landscapes."""
    dgm_f = dgm[np.isfinite(dgm).all(axis=1)]
    if len(dgm_f) == 0:
        return np.zeros((n_landscapes, n_bins))
    if max_val is None:
        max_val = dgm_f[:, 1].max()
    if max_val == 0:
        return np.zeros((n_landscapes, n_bins))
    thresholds = np.linspace(0, max_val, n_bins)
    # For each threshold t, compute tent function values
    tent_values = np.zeros((len(dgm_f), n_bins))
    for i, (b, d) in enumerate(dgm_f):
        mid = (b + d) / 2
        half_life = (d - b) / 2
        for j, t in enumerate(thresholds):
            if b <= t <= d:
                tent_values[i, j] = min(t - b, d - t)
    # Sort at each threshold and take top k
    landscapes = np.zeros((n_landscapes, n_bins))
    for j in range(n_bins):
        sorted_vals = np.sort(tent_values[:, j])[::-1]
        for k in range(min(n_landscapes, len(sorted_vals))):
            landscapes[k, j] = sorted_vals[k]
    return landscapes


def _phd(dgm):
    """Persistent homology dimension (slope of log-log Betti curve)."""
    dgm_f = dgm[np.isfinite(dgm).all(axis=1)]
    if len(dgm_f) < 3:
        return 0.0
    lifetimes = dgm_f[:, 1] - dgm_f[:, 0]
    lifetimes = np.sort(lifetimes)[::-1]
    lifetimes = lifetimes[lifetimes > 0]
    if len(lifetimes) < 3:
        return 0.0
    # Log-log slope of survival function
    n = len(lifetimes)
    log_eps = np.log(lifetimes + 1e-10)
    log_rank = np.log(np.arange(1, n + 1))
    # Linear fit
    if np.std(log_eps) < 1e-10:
        return 0.0
    slope = np.polyfit(log_eps, log_rank, 1)[0]
    return float(slope)


class TDAFeatureExtractor:
    """Compute TDA features for a pair of windows."""

    def __init__(self, subsample_size=100, pca_dim=50, maxdim=1):
        self.subsample_size = subsample_size
        self.pca_dim = pca_dim
        self.maxdim = maxdim
        self.pca = None

    def _preprocess(self, window, rng=None):
        """Subsample and apply PCA."""
        if rng is None:
            rng = np.random.default_rng(0)
        n = len(window)
        if n > self.subsample_size:
            idx = rng.choice(n, self.subsample_size, replace=False)
            window = window[idx]
        if self.pca_dim is not None and self.pca_dim < window.shape[1]:
            # Ensure PCA components don't exceed n_samples
            effective_dim = min(self.pca_dim, window.shape[0] - 1)
            if effective_dim < 2:
                return window
            if self.pca is None:
                self.pca = PCA(n_components=effective_dim)
                window = self.pca.fit_transform(window)
            else:
                window = self.pca.transform(window)
        return window

    def compute_all(self, ref_window, test_window, rng=None):
        """Compute all TDA drift scores between ref and test windows.
        Returns dict of {method_name: (score, runtime_diagram_ms, runtime_feature_ms)}.
        """
        if rng is None:
            rng = np.random.default_rng(0)

        # Preprocess
        ref_proc = self._preprocess(ref_window, rng)
        test_proc = self._preprocess(test_window, rng)

        # Compute persistence diagrams (timed)
        t0 = time.perf_counter()
        ref_dgms = _compute_persistence(ref_proc, self.maxdim)
        test_dgms = _compute_persistence(test_proc, self.maxdim)
        runtime_diagram = (time.perf_counter() - t0) * 1000  # ms

        results = {}

        # Persistence entropy H0
        t0 = time.perf_counter()
        pe_ref_h0 = _persistence_entropy(ref_dgms[0])
        pe_test_h0 = _persistence_entropy(test_dgms[0])
        score = abs(pe_test_h0 - pe_ref_h0)
        rt = (time.perf_counter() - t0) * 1000
        results["pers_entropy_h0"] = (score, runtime_diagram, rt)

        # Persistence entropy H1
        t0 = time.perf_counter()
        pe_ref_h1 = _persistence_entropy(ref_dgms[1])
        pe_test_h1 = _persistence_entropy(test_dgms[1])
        score = abs(pe_test_h1 - pe_ref_h1)
        rt = (time.perf_counter() - t0) * 1000
        results["pers_entropy_h1"] = (score, runtime_diagram, rt)

        # Wasserstein distance H0
        t0 = time.perf_counter()
        score = _wasserstein_distance(ref_dgms[0], test_dgms[0])
        rt = (time.perf_counter() - t0) * 1000
        results["wasserstein_h0"] = (score, runtime_diagram, rt)

        # Wasserstein distance H1
        t0 = time.perf_counter()
        score = _wasserstein_distance(ref_dgms[1], test_dgms[1])
        rt = (time.perf_counter() - t0) * 1000
        results["wasserstein_h1"] = (score, runtime_diagram, rt)

        # Betti curve distance H0
        t0 = time.perf_counter()
        bc_ref = _betti_curve(ref_dgms[0])
        bc_test = _betti_curve(test_dgms[0])
        score = float(np.linalg.norm(bc_ref - bc_test))
        rt = (time.perf_counter() - t0) * 1000
        results["betti_curve_h0"] = (score, runtime_diagram, rt)

        # Betti curve distance H1
        t0 = time.perf_counter()
        bc_ref = _betti_curve(ref_dgms[1])
        bc_test = _betti_curve(test_dgms[1])
        score = float(np.linalg.norm(bc_ref - bc_test))
        rt = (time.perf_counter() - t0) * 1000
        results["betti_curve_h1"] = (score, runtime_diagram, rt)

        # Persistence landscapes H1
        t0 = time.perf_counter()
        pl_ref = _persistence_landscape(ref_dgms[1])
        pl_test = _persistence_landscape(test_dgms[1])
        score = float(np.linalg.norm(pl_ref - pl_test))
        rt = (time.perf_counter() - t0) * 1000
        results["pers_landscape_h1"] = (score, runtime_diagram, rt)

        # PHD H0
        t0 = time.perf_counter()
        phd_ref = _phd(ref_dgms[0])
        phd_test = _phd(test_dgms[0])
        score = abs(phd_test - phd_ref)
        rt = (time.perf_counter() - t0) * 1000
        results["phd_h0"] = (score, runtime_diagram, rt)

        return results


# ============================================================================
# UNIFIED INTERFACE
# ============================================================================

CLASSICAL_METHODS = {
    "centroid_shift": centroid_shift,
    "covariance_shift": covariance_shift,
    "mmd_rbf": mmd_rbf,
    "energy_distance": energy_distance,
    "knn_distance": knn_distance,
    "c2st": classifier_two_sample,
}

TDA_METHODS = [
    "pers_entropy_h0", "pers_entropy_h1",
    "wasserstein_h0", "wasserstein_h1",
    "betti_curve_h0", "betti_curve_h1",
    "pers_landscape_h1", "phd_h0",
]


def compute_all_scores(ref_window, test_window, tda_extractor=None, rng=None):
    """Compute all method scores for a window pair.
    Returns dict of {method: (score, total_runtime_ms, diagram_ms, feature_ms)}.
    """
    results = {}

    # Classical methods
    for name, func in CLASSICAL_METHODS.items():
        t0 = time.perf_counter()
        score = func(ref_window, test_window)
        rt = (time.perf_counter() - t0) * 1000
        results[name] = (score, rt, 0.0, rt)

    # TDA methods
    if tda_extractor is not None:
        tda_results = tda_extractor.compute_all(ref_window, test_window, rng)
        for name, (score, diag_ms, feat_ms) in tda_results.items():
            results[name] = (score, diag_ms + feat_ms, diag_ms, feat_ms)

    return results
