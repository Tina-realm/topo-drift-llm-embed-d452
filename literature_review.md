# Literature Review: Topological Drift Detection for LLM Embedding Streams

## Research Area Overview

This review covers the intersection of three areas: (1) topological data analysis (TDA) applied to machine learning, (2) unsupervised distribution drift detection in deployed ML systems, and (3) two-sample testing methods for high-dimensional embeddings. The core hypothesis is that persistent-homology-based summaries of embedding point clouds detect distribution drift more sensitively than conventional unsupervised methods (centroid shift, covariance shift, MMD, energy distance, classifier two-sample tests), particularly when drift alters geometric/topological structure without large changes in low-order statistics.

---

## Key Papers (Deep Read)

### 1. DriftLens: Unsupervised Concept Drift Detection from Deep Learning Representations in Real-time
- **Authors**: Greco, Vacchetti, Apiletti, Cerquitelli
- **Year**: 2024 (arXiv:2406.17813)
- **Key Contribution**: Unsupervised framework using Fréchet Drift Distance (FDD) on Gaussian-modeled embedding distributions, with per-label and per-batch analysis.
- **Methodology**: Extracts embeddings from DL classifier's penultimate layer, applies PCA for dimensionality reduction (d'=150 per-batch, d'_l=75 per-label), models as multivariate Gaussians, computes Fréchet distance (Wasserstein-2) between reference and window distributions. Threshold estimated via bootstrap on 10,000 random windows from held-out data.
- **Datasets**: AG News (4-class topic, BERT/DistilBERT/RoBERTa), 20 Newsgroups (5 macro-labels, BERT), Bias in Bios, MNIST, Intel Image, STL-10, FairFace, Common Voice.
- **Drift Types**: New class injection (most common), feature perturbation (blur), subgroup bias (gender/race).
- **Baselines**: MMD, KS, LSDD, CVM (all from Alibi Detect library). p-value threshold 0.05.
- **Evaluation Metrics**: Accuracy at drift severities D%∈{0,5,10,15,20%}, Harmonic Drift Detection (HDD) = harmonic mean of A_0% and avg(A_5%,...,A_20%).
- **Key Results**: Outperforms baselines in 15/17 use cases. Average HDD 0.82 (large) vs MMD 0.57. At least 5x faster. Drift curves correlate with severity (Spearman ≥ 0.85).
- **Code**: https://github.com/grecosalvatore/drift-lens
- **Limitations**: Only captures first two moments (mean, covariance). Assumes Gaussian embeddings. Does not test centroid-preserving drifts (topological reorganization). FDD is a scalar — no structural drift information.
- **Relevance**: Direct baseline and comparison target. Uses our exact datasets (AG News, 20 Newsgroups). The Gaussian assumption and FDD's reliance on first two moments is precisely the gap persistent homology aims to fill — TDA captures higher-order topological structure (connected components, loops, voids) that FDD misses.

### 2. MMD on Exponential Windows for Online Change Detection (MMDEW)
- **Authors**: Kalinke, Heyden, Gntuni, Fouché, Böhm (KIT)
- **Year**: 2022 (arXiv:2205.12706, updated 2025)
- **Key Contribution**: O(log²t) online change detection using MMD with exponential windowing data structure.
- **Methodology**: Maintains base-2 exponential windows storing logarithmic subsamples. MMD computed between neighboring windows via precomputed kernel summaries (XX, XY scalars). Gaussian RBF kernel with median heuristic bandwidth on first 100 observations. Distribution-free threshold via McDiarmid's inequality with Bonferroni correction.
- **Datasets**: Synthetic (5D, 20D Gaussian, Laplace, mixed), CIFAR10, FashionMNIST, Gas, HAR, MNIST.
- **Baselines**: ADWINK, WATCH, Scan B-Statistics, NEWMA, D3, IBDD, OKCUSUM, CvM CPM, non-parametric Focus.
- **Key Results**: Best F1 on 4/5 real datasets at β=1. ~100% PCD. Detects both mean shifts AND correlation shifts (unlike univariate methods). O(log²t) runtime confirmed empirically.
- **Code**: https://github.com/FlopsKa/mmdew-change-detector
- **Relevance**: Primary MMD baseline for our experiments. Key parameters: Gaussian RBF, median heuristic bandwidth, α∈{0.001,0.01,0.1,0.2}. Can detect correlation shifts but may miss topological changes that don't manifest as kernel mean embedding changes.

### 3. Uncovering Drift in Textual Data (Khaki et al.)
- **Authors**: Khaki, Aditya, Karnin, Ma, Pan, Chandrashekar (Amazon)
- **Year**: 2023 (arXiv:2309.03831)
- **Key Contribution**: MMD + bootstrap sliding-window pipeline for unsupervised drift detection on BERT embeddings of production text data.
- **Methodology**: Encode text with BERT, divide into mini-batches (size 64), compute average embedding per batch, sliding-window MMD with bootstrap (K=50 iterations) for null distribution estimation. Returns overall drift score and highest-MMD window.
- **Datasets**: Internal Amazon shopping intent data (~800K train, ~150K test, ~3 years), AG News, Yelp Review.
- **Drift Types**: Temporal/natural production drift, synthetic class-imbalance (varying positive class %).
- **Key Results**: MMD-BCE correlation 76.9%, MMD-AUC correlation -65.2%. Mitigation: 59.68% FAR vs 73.15% baseline.
- **Limitations**: No comparison to other drift detectors. Only class-imbalance drift tested in controlled experiments. No threshold calibration strategy. No detection latency or false alarm rate reported.
- **Relevance**: Validates BERT embeddings as suitable for drift detection. Provides MMD+bootstrap as additional baseline variant. Their controlled drift (class imbalance only) highlights the gap: centroid-preserving drifts (subtopic reweighting, style shifts) are not tested — exactly where TDA should excel.

### 4. Matryoshka Representation Learning (MRL)
- **Authors**: Kusupati, Bhatt, Rege, Wallingford, Sinha et al.
- **Year**: 2022 (arXiv:2205.13147, NeurIPS 2022)
- **Key Contribution**: Training framework producing nested, multi-granularity embeddings where any prefix z_{1:m} is a valid representation.
- **Methodology**: Multi-task loss across O(log d) nesting dimensions {8,16,32,...,2048}. Single forward pass, free truncation at inference.
- **Key Results**: Matches independently-trained fixed-dimension models at every granularity. 14x speedup for retrieval via adaptive shortlisting.
- **Relevance**: Critical for making TDA-based drift detection computationally tractable. Persistent homology scales poorly with ambient dimension; MRL enables operating on 32-128 dim prefixes without quality loss. Enables multi-resolution TDA: cheap low-dim monitoring + periodic high-dim deep analysis.

---

## Additional Papers (Abstract-Level Review)

### Two-Sample Testing / MMD Family
| Paper | arXiv | Year | Key Idea |
|---|---|---|---|
| Learning Deep Kernels for Non-Parametric Two-Sample Tests | 2002.09116 | 2020 | Deep network kernels maximizing MMD test power |
| MMD Aggregated Two-Sample Test (MMDAgg) | 2110.15073 | 2021 | Adaptive kernel aggregation, minimax optimal |
| MMD-FUSE | 2306.08777 | 2023 | Learns optimal kernel combinations without data splitting |

### TDA / Persistent Homology
| Paper | arXiv | Year | Key Idea |
|---|---|---|---|
| Sliced Wasserstein Kernel for Persistence Diagrams | 1706.03358 | 2017 | Stable, discriminative kernel for persistence diagrams — enables kernel-based hypothesis testing on TDA features |
| Quantum Persistent Homology for Time Series | 2211.04465 | 2022 | PH via Takens embedding for time series — transferable methodology |
| Anomalous Trajectories via Persistent Homology | 2410.03889 | 2024 | TDA for anomaly detection in spatiotemporal data |

### Unsupervised Drift Detection
| Paper | arXiv | Year | Key Idea |
|---|---|---|---|
| Zero-Shot Embedding Drift Detection for LLMs | 2601.12359 | 2026 | Embedding-space drift in LLM inputs (>93% accuracy) |
| Online Drift Detection with Maximum Concept Discrepancy | 2407.05375 | 2024 | Contrastive learning for label-free concept drift detection |

### Off-Topic (Likely Wrong arXiv IDs in Specification)
| Paper | arXiv | Year | Note |
|---|---|---|---|
| Quantum fluctuations near Landauer limit | 2007.01882 | 2020 | Quantum physics — not relevant |
| zeus: Ensemble Slice Sampling | 2105.03468 | 2021 | MCMC sampling — not relevant |

---

## Common Methodologies Across Papers

### Drift Detection Approaches
1. **Distribution Distance Methods**: FDD/Wasserstein-2 (DriftLens), MMD (MMDEW, Khaki et al.), KS test, LSDD, CVM
2. **Kernel Two-Sample Tests**: MMD with Gaussian RBF kernel (most common), deep kernels, aggregated kernels
3. **Classifier-Based**: Train binary classifier to distinguish reference vs. new windows (D3)
4. **Embedding-Based**: All modern methods operate in embedding space rather than raw input space

### Persistent Homology Pipeline (Our Proposed Approach)
1. Embed text with transformer model → point cloud in R^d
2. Optionally reduce dimension (MRL prefix or PCA)
3. Compute Vietoris-Rips or alpha complex filtration
4. Extract persistence diagrams (birth-death pairs for H0, H1, H2)
5. Compare reference vs. window diagrams via Wasserstein/bottleneck distance or persistence statistics
6. Statistical testing: permutation test or bootstrap on topological summary statistics

---

## Standard Baselines (Recommended for Our Experiments)

Based on the literature, these baselines should be included:

1. **MMD** (Gretton et al. 2012) — Gaussian RBF kernel, median heuristic bandwidth. Implementation: alibi-detect library.
2. **MMDEW** (Kalinke et al. 2022) — Online variant with exponential windows. Implementation: github.com/FlopsKa/mmdew-change-detector.
3. **DriftLens / FDD** (Greco et al. 2024) — Fréchet distance on Gaussian-modeled embeddings. Implementation: github.com/grecosalvatore/drift-lens.
4. **KS Test** (Kolmogorov-Smirnov) — Per-dimension, Bonferroni corrected. Implementation: alibi-detect.
5. **LSDD** (Least-Squares Density Difference) — Implementation: alibi-detect.
6. **CVM** (Cramér-von Mises) — Implementation: alibi-detect.
7. **Centroid Shift** — L2 distance between mean embeddings (simplest baseline).
8. **Covariance Shift** — Fréchet distance without topological features (ablation of DriftLens).
9. **Energy Distance** — Kernel-free two-sample test.
10. **Classifier Two-Sample Test (C2ST)** — Train classifier to distinguish distributions.

---

## Evaluation Metrics (from Literature)

1. **HDD** (Harmonic Drift Detection) — DriftLens metric: harmonic mean of no-drift accuracy and drift detection accuracy across severities.
2. **F1 Score** — MMDEW metric: with tolerance window β.
3. **PCD** (Percentage of Changes Detected) — True positive rate for change points.
4. **MTD/EDD** (Mean Time to Detection / Expected Detection Delay) — Latency.
5. **ARL** (Average Run Length) — False positive rate characterization.
6. **Spearman Correlation** — Between drift score and actual drift severity.
7. **Type I Error Rate** — False alarm rate at 0% drift.
8. **Statistical Power** — Detection rate at various drift severities.

---

## Datasets in the Literature

| Dataset | Used By | Task | Drift Simulation |
|---|---|---|---|
| AG News | DriftLens, Khaki et al. | 4-class topic classification | New class injection (Sci/Tech) |
| 20 Newsgroups | DriftLens | 5 macro-label topic detection | New macro-label (Recreation); subtopic reweighting |
| Yelp Review | Khaki et al. | Sentiment (binary) | Class imbalance shift |
| Bias in Bios | DriftLens | Occupation classification | Gender bias (subgroup shift) |
| CIFAR10 | MMDEW | Image classification | Class-ordered sequencing |
| MNIST | DriftLens, MMDEW | Digit classification | New digits |
| Gas Sensor Drift | MMDEW | Sensor classification | Real distribution drift over time |

---

## Gaps and Opportunities

1. **No existing work applies persistent homology to drift detection in LLM embeddings.** TDA has been applied to time series, trajectories, and medical data, but not to NLP embedding streams.

2. **All current methods capture low-order statistics.** FDD captures mean+covariance. MMD captures kernel mean embedding. Neither explicitly captures topological structure (clusters, loops, voids).

3. **Centroid-preserving drifts are undertested.** DriftLens and Khaki et al. primarily test new-class injection and class-imbalance shifts. Subtopic reweighting, style perturbation, and topological reorganization (where means stay similar but structure changes) are not systematically evaluated.

4. **The Gaussian assumption is limiting.** DriftLens explicitly assumes Gaussian embeddings. Real embedding distributions often have complex, multi-modal structure that TDA naturally captures.

5. **No multi-resolution drift detection exists.** MRL enables operating at multiple embedding dimensions. Combined with TDA's natural multi-scale analysis (filtration parameter), this creates a novel multi-resolution drift detection framework.

---

## Recommendations for Our Experiment

### Primary Datasets
1. **AG News** — Well-established, used by both DriftLens and Khaki et al. 4 classes enable diverse drift simulation (new class, subtopic reweighting).
2. **20 Newsgroups** — Hierarchical label structure enables subtle drifts (subtopic reweighting within macro-categories). DriftLens shows use case 3 (subset of Recreation as drift) is particularly challenging.

### Drift Types to Test
1. **New class injection** (standard, from DriftLens) — baseline comparison
2. **Subtopic reweighting** (centroid-preserving) — our key advantage scenario
3. **Style perturbation** (paraphrase, formality shift) — centroid-preserving
4. **Topological reorganization** (cluster merge/split without mean shift) — synthetic, designed to favor TDA

### Recommended Baselines
MMD (alibi-detect), DriftLens/FDD, KS, LSDD, CVM, centroid shift, energy distance, C2ST.

### Recommended Metrics
HDD (for DriftLens comparability), AUC, Type I error rate, detection power at varying severity, Spearman correlation with drift severity. For online: MTD/EDD.

### Embedding Models
- sentence-transformers/all-MiniLM-L6-v2 (fast, 384-dim)
- BERT-base-uncased (768-dim, standard from DriftLens)
- Optionally: Matryoshka-trained model for dimension flexibility

### TDA Libraries
- **ripser** (fast Vietoris-Rips persistent homology)
- **persim** (persistence diagram distances: Wasserstein, bottleneck, sliced Wasserstein)
- **giotto-tda** (comprehensive TDA pipeline with sklearn interface)

### Key Design Decisions
1. **Window size**: Match DriftLens settings (mw ∈ {250, 500, 1000, 2000})
2. **Dimension reduction**: PCA to d'∈{50, 100, 150} or MRL prefix
3. **Homology dimensions**: H0 (connected components) and H1 (loops) are most informative
4. **Persistence summary**: Wasserstein-1 distance between persistence diagrams, or persistence statistics (total persistence, Betti curves, persistence entropy)
5. **Statistical testing**: Permutation test on topological distance (1000 permutations)
