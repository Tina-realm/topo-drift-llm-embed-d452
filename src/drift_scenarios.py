"""Drift scenario generation for embedding streams."""
import numpy as np
from typing import Tuple, List


def _sample_class(embeddings, labels, cls, n, rng):
    """Sample n embeddings from a specific class."""
    idx = np.where(labels == cls)[0]
    chosen = rng.choice(idx, size=min(n, len(idx)), replace=len(idx) < n)
    return embeddings[chosen]


def create_reference_windows(embeddings, labels, n_windows, window_size, rng,
                             class_subset=None):
    """Create reference windows with uniform class distribution (no drift)."""
    if class_subset is None:
        class_subset = np.unique(labels)
    windows = []
    for _ in range(n_windows):
        per_class = window_size // len(class_subset)
        remainder = window_size - per_class * len(class_subset)
        parts = []
        for i, c in enumerate(class_subset):
            n = per_class + (1 if i < remainder else 0)
            parts.append(_sample_class(embeddings, labels, c, n, rng))
        window = np.vstack(parts)
        rng.shuffle(window)
        windows.append(window)
    return windows


def scenario_no_drift(embeddings, labels, n_windows, window_size, rng,
                      class_subset=None):
    """Control: no drift, same distribution throughout."""
    return create_reference_windows(embeddings, labels, n_windows, window_size,
                                    rng, class_subset), [0] * n_windows


def scenario_abrupt_topic(embeddings, labels, n_ref, n_drift, window_size, rng,
                          class_from, class_to):
    """Abrupt topic drift: switch from class_from dominated to class_to dominated."""
    classes = np.unique(labels)
    # Reference windows: uniform across all classes
    ref_windows = create_reference_windows(embeddings, labels, n_ref, window_size,
                                           rng, classes)
    # Drift windows: 80% class_to, 20% others
    drift_windows = []
    other_classes = [c for c in classes if c != class_to]
    for _ in range(n_drift):
        n_drift_class = int(window_size * 0.8)
        n_other = window_size - n_drift_class
        parts = [_sample_class(embeddings, labels, class_to, n_drift_class, rng)]
        per_other = n_other // len(other_classes)
        for c in other_classes:
            parts.append(_sample_class(embeddings, labels, c, per_other, rng))
        # pad if needed
        total = sum(p.shape[0] for p in parts)
        if total < window_size:
            parts.append(_sample_class(embeddings, labels, other_classes[0],
                                       window_size - total, rng))
        window = np.vstack(parts)[:window_size]
        rng.shuffle(window)
        drift_windows.append(window)
    labels_out = [0] * n_ref + [1] * n_drift
    return ref_windows + drift_windows, labels_out


def scenario_gradual_topic(embeddings, labels, n_ref, n_drift, window_size, rng,
                           class_from, class_to, n_transition=5):
    """Gradual topic drift: linear increase of class_to proportion over n_transition windows."""
    classes = np.unique(labels)
    ref_windows = create_reference_windows(embeddings, labels, n_ref, window_size,
                                           rng, classes)
    drift_windows = []
    for i in range(n_drift):
        # Proportion of drift class increases linearly
        alpha = min(1.0, (i + 1) / n_transition) * 0.7 + 0.1  # 10% -> 80%
        n_drift_class = int(window_size * alpha)
        n_other = window_size - n_drift_class
        other_classes = [c for c in classes if c != class_to]
        parts = [_sample_class(embeddings, labels, class_to, n_drift_class, rng)]
        per_other = max(1, n_other // len(other_classes))
        for c in other_classes[:n_other]:
            parts.append(_sample_class(embeddings, labels, c, per_other, rng))
        total = sum(p.shape[0] for p in parts)
        if total < window_size:
            parts.append(_sample_class(embeddings, labels, other_classes[0],
                                       window_size - total, rng))
        window = np.vstack(parts)[:window_size]
        rng.shuffle(window)
        drift_windows.append(window)
    labels_out = [0] * n_ref + [1] * n_drift
    return ref_windows + drift_windows, labels_out


def scenario_subtopic_reweighting(embeddings, labels, n_ref, n_drift, window_size,
                                  rng, target_class):
    """Centroid-preserving: change subtopic proportions within a class.

    Split target class into 2 halves via k-means. Reference has 50/50 split,
    drift has 90/10 split. Other classes stay uniform.
    """
    from sklearn.cluster import KMeans

    classes = np.unique(labels)
    target_idx = np.where(labels == target_class)[0]
    target_emb = embeddings[target_idx]

    # Split target class into 2 subtopics
    km = KMeans(n_clusters=2, random_state=42, n_init=5).fit(target_emb)
    sub_labels = km.labels_
    sub0_idx = target_idx[sub_labels == 0]
    sub1_idx = target_idx[sub_labels == 1]

    other_classes = [c for c in classes if c != target_class]
    n_target = window_size // len(classes)
    n_per_other = (window_size - n_target) // len(other_classes)

    def make_window(sub0_frac):
        parts = []
        n_sub0 = int(n_target * sub0_frac)
        n_sub1 = n_target - n_sub0
        parts.append(embeddings[rng.choice(sub0_idx, n_sub0, replace=True)])
        parts.append(embeddings[rng.choice(sub1_idx, n_sub1, replace=True)])
        for c in other_classes:
            parts.append(_sample_class(embeddings, labels, c, n_per_other, rng))
        total = sum(p.shape[0] for p in parts)
        if total < window_size:
            parts.append(_sample_class(embeddings, labels, other_classes[0],
                                       window_size - total, rng))
        w = np.vstack(parts)[:window_size]
        rng.shuffle(w)
        return w

    ref_windows = [make_window(0.5) for _ in range(n_ref)]
    drift_windows = [make_window(0.9) for _ in range(n_drift)]  # 90/10 split
    labels_out = [0] * n_ref + [1] * n_drift
    return ref_windows + drift_windows, labels_out


def scenario_style_perturbation(embeddings, labels, n_ref, n_drift, window_size,
                                rng):
    """Style perturbation: add controlled noise that preserves centroid approximately.

    For each drift window, add noise orthogonal to the mean direction to change
    geometry without shifting the centroid.
    """
    classes = np.unique(labels)
    ref_windows = create_reference_windows(embeddings, labels, n_ref, window_size,
                                           rng, classes)
    drift_windows = []
    for _ in range(n_drift):
        # Start with a normal window
        window = create_reference_windows(embeddings, labels, 1, window_size,
                                          rng, classes)[0]
        # Add structured noise: different noise per half of the window
        centroid = window.mean(axis=0)
        noise_scale = 0.15 * np.std(window, axis=0).mean()
        half = window_size // 2
        # Push first half one way, second half the opposite way (preserves centroid)
        direction = rng.standard_normal(window.shape[1]).astype(np.float32)
        direction = direction / (np.linalg.norm(direction) + 1e-10)
        window[:half] += noise_scale * direction
        window[half:] -= noise_scale * direction * (half / (window_size - half))
        rng.shuffle(window)
        drift_windows.append(window)
    labels_out = [0] * n_ref + [1] * n_drift
    return ref_windows + drift_windows, labels_out


def scenario_geometric_reorganization(embeddings, labels, n_ref, n_drift,
                                      window_size, rng):
    """Centroid-preserving geometric reorganization on real data.

    Reference: sample uniformly. Drift: cluster the window into k groups,
    then swap cluster assignments (move points toward other cluster centers)
    while preserving the overall centroid.
    """
    from sklearn.cluster import KMeans

    classes = np.unique(labels)
    ref_windows = create_reference_windows(embeddings, labels, n_ref, window_size,
                                           rng, classes)
    drift_windows = []
    for _ in range(n_drift):
        window = create_reference_windows(embeddings, labels, 1, window_size,
                                          rng, classes)[0].copy()
        centroid_before = window.mean(axis=0).copy()

        # Cluster into 3 groups
        km = KMeans(n_clusters=3, random_state=rng.integers(10000), n_init=3).fit(window)
        cluster_labels = km.labels_
        centers = km.cluster_centers_

        # Rotate cluster assignments: points in cluster 0 move toward center 1, etc.
        for i in range(3):
            mask = cluster_labels == i
            target_center = centers[(i + 1) % 3]
            current_center = centers[i]
            shift = 0.4 * (target_center - current_center)
            window[mask] += shift

        # Re-center to preserve centroid exactly
        centroid_after = window.mean(axis=0)
        window += (centroid_before - centroid_after)

        rng.shuffle(window)
        drift_windows.append(window)
    labels_out = [0] * n_ref + [1] * n_drift
    return ref_windows + drift_windows, labels_out


def scenario_domain_shift(embeddings, labels, n_ref, n_drift, window_size, rng,
                          ref_classes, drift_classes):
    """Domain shift: reference from one set of classes, drift from another related set."""
    ref_windows = create_reference_windows(embeddings, labels, n_ref, window_size,
                                           rng, ref_classes)
    drift_windows = create_reference_windows(embeddings, labels, n_drift, window_size,
                                             rng, drift_classes)
    labels_out = [0] * n_ref + [1] * n_drift
    return ref_windows + drift_windows, labels_out


def get_all_scenarios(embeddings, labels, dataset_name, n_ref=10, n_drift=10,
                      window_size=100, seed=42):
    """Generate all 7 drift scenarios for a dataset."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    scenarios = {}

    # 1. No drift control
    windows, labs = scenario_no_drift(embeddings, labels, n_ref + n_drift,
                                      window_size, rng, classes)
    scenarios["no_drift"] = (windows, labs)

    # 2. Abrupt topic drift
    windows, labs = scenario_abrupt_topic(embeddings, labels, n_ref, n_drift,
                                          window_size, rng, classes[0], classes[-1])
    scenarios["abrupt_topic"] = (windows, labs)

    # 3. Gradual topic drift
    windows, labs = scenario_gradual_topic(embeddings, labels, n_ref, n_drift,
                                           window_size, rng, classes[0], classes[-1])
    scenarios["gradual_topic"] = (windows, labs)

    # 4. Domain shift
    if dataset_name == "20newsgroups":
        # comp.* (0-4) vs sci.* (15-18)
        ref_cls = np.array([c for c in classes if c <= 4])
        drift_cls = np.array([c for c in classes if 15 <= c <= 18])
        if len(ref_cls) >= 2 and len(drift_cls) >= 2:
            windows, labs = scenario_domain_shift(embeddings, labels, n_ref, n_drift,
                                                  window_size, rng, ref_cls, drift_cls)
            scenarios["domain_shift"] = (windows, labs)
    if "domain_shift" not in scenarios:
        # For AG News: classes 0,1 vs 2,3
        half = len(classes) // 2
        windows, labs = scenario_domain_shift(embeddings, labels, n_ref, n_drift,
                                              window_size, rng,
                                              classes[:half], classes[half:])
        scenarios["domain_shift"] = (windows, labs)

    # 5. Subtopic reweighting (centroid-preserving)
    windows, labs = scenario_subtopic_reweighting(embeddings, labels, n_ref, n_drift,
                                                  window_size, rng, classes[0])
    scenarios["subtopic_reweight"] = (windows, labs)

    # 6. Style perturbation (centroid-preserving)
    windows, labs = scenario_style_perturbation(embeddings, labels, n_ref, n_drift,
                                                window_size, rng)
    scenarios["style_perturb"] = (windows, labs)

    # 7. Geometric reorganization (centroid-preserving)
    windows, labs = scenario_geometric_reorganization(embeddings, labels, n_ref, n_drift,
                                                      window_size, rng)
    scenarios["geo_reorg"] = (windows, labs)

    return scenarios
