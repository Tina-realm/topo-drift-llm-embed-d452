# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project on **Topological Drift Detection for LLM Embedding Streams**. Resources include academic papers, datasets, and code repositories needed for experimentation.

---

## Papers
Total papers downloaded: **14**

| # | Title | Authors | Year | File | Key Info |
|---|-------|---------|------|------|----------|
| 1 | Matryoshka Representation Learning | Kusupati et al. | 2022 | papers/2205.13147.pdf | Flexible-dim embeddings for efficient TDA |
| 2 | zeus: Ensemble Slice Sampling | Karamanis et al. | 2021 | papers/2105.03468.pdf | Off-topic (wrong arXiv ID) |
| 3 | Quantum fluctuations near Landauer limit | Miller et al. | 2020 | papers/2007.01882.pdf | Off-topic (wrong arXiv ID) |
| 4 | Uncovering Drift in Textual Data | Khaki et al. (Amazon) | 2023 | papers/2309.03831.pdf | MMD+bootstrap on BERT embeddings |
| 5 | MMDEW: MMD on Exponential Windows | Kalinke et al. (KIT) | 2022 | papers/2205.12706.pdf | O(log²t) online MMD change detection |
| 6 | DriftLens: Unsupervised Concept Drift Detection | Greco et al. | 2024 | papers/2406.17813.pdf | SOTA drift detector, FDD on Gaussian embeddings |
| 7 | Learning Deep Kernels for Two-Sample Tests | Liu et al. | 2020 | papers/2002.09116.pdf | Deep kernel MMD baseline |
| 8 | MMD Aggregated Two-Sample Test (MMDAgg) | Schrab et al. | 2021 | papers/2110.15073.pdf | Adaptive kernel aggregation |
| 9 | MMD-FUSE | Biggs et al. | 2023 | papers/2306.08777.pdf | Kernel combination learning |
| 10 | Sliced Wasserstein Kernel for Persistence Diagrams | Carriere et al. | 2017 | papers/1706.03358.pdf | Kernel for TDA features |
| 11 | Quantum Persistent Homology for Time Series | Ameneyro et al. | 2022 | papers/2211.04465.pdf | PH on temporal data |
| 12 | Anomalous Trajectories via Persistent Homology | - | 2024 | papers/2410.03889.pdf | TDA anomaly detection |
| 13 | Online Drift Detection with Max Concept Discrepancy | - | 2024 | papers/2407.05375.pdf | Contrastive drift detection |
| 14 | Zero-Shot Embedding Drift Detection for LLMs | - | 2026 | papers/2601.12359.pdf | LLM embedding drift |

See `papers/README.md` for detailed descriptions.

---

## Datasets
Total datasets downloaded: **2**

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| AG News | HuggingFace `ag_news` | 120K train, 7.6K test | 4-class topic classification | datasets/ag_news/ | Used by DriftLens and Khaki et al. |
| 20 Newsgroups | scikit-learn | 11.3K train, 7.5K test | 20-class newsgroup classification | datasets/20newsgroups/ | Hierarchical labels enable subtle drift |

See `datasets/README.md` for detailed descriptions and download instructions.

---

## Code Repositories
Total repositories cloned: **6**

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| MMDEW | github.com/FlopsKa/mmdew-change-detector | Online MMD change detection | code/mmdew/ | Primary MMD baseline |
| DriftLens | github.com/grecosalvatore/drift-lens | Fréchet distance drift detection | code/driftlens/ | SOTA baseline, uses our datasets |
| Alibi Detect | github.com/SeldonIO/alibi-detect | Drift detection library (MMD, KS, LSDD, CVM) | code/alibi-detect/ | Baseline implementations |
| Giotto-TDA | github.com/giotto-ai/giotto-tda | TDA with sklearn interface | code/giotto-tda/ | PH computation, diagram features |
| Ripser.py | github.com/scikit-tda/ripser.py | Fast Vietoris-Rips PH | code/ripser/ | Fastest PH computation |
| Persim | github.com/scikit-tda/persim | Persistence diagram distances | code/persim/ | Wasserstein, bottleneck, sliced Wasserstein |

See `code/README.md` for detailed descriptions.

---

## Resource Gathering Notes

### Search Strategy
1. Paper-finder service (unavailable — service not running)
2. arXiv API queries: "persistent homology drift detection", "topological data analysis embedding drift", "two-sample test distribution shift"
3. Semantic Scholar API (rate-limited, partial results)
4. Manual search based on references in key papers

### Selection Criteria
- Direct relevance to drift detection in embedding spaces
- Persistent homology / TDA methodology papers
- Two-sample testing baselines (MMD family)
- Papers using our target datasets (AG News, 20 Newsgroups)
- Code availability for reproducibility

### Challenges Encountered
- Paper-finder service not running; relied on API + manual search
- Semantic Scholar API rate-limited (429 errors)
- Two user-specified arXiv IDs (2007.01882, 2105.03468) map to off-topic papers (quantum physics, MCMC)
- DriftLens paper PDF very large (38MB); required chunk-by-chunk reading

### Gaps and Workarounds
- **No existing TDA drift detection paper found**: This confirms the novelty of our approach. We bridge TDA papers (persistence diagrams, Wasserstein kernels) with drift detection papers (MMDEW, DriftLens).
- **No centroid-preserving drift benchmark**: Existing papers mostly test new-class injection. We will need to design synthetic centroid-preserving drifts (subtopic reweighting, cluster reorganization).

---

## Recommendations for Experiment Design

### 1. Primary Datasets
- **AG News**: Larger, cleaner, well-benchmarked. Use for main comparisons.
- **20 Newsgroups**: Hierarchical structure enables subtle drifts. Use for centroid-preserving drift experiments.

### 2. Baseline Methods
- **Tier 1 (must-have)**: MMD (alibi-detect), DriftLens/FDD, KS test
- **Tier 2 (important)**: LSDD, CVM, centroid shift (L2 on means), energy distance
- **Tier 3 (if time permits)**: MMDEW (online), C2ST, deep kernel MMD

### 3. Evaluation Metrics
- HDD (DriftLens comparability), detection accuracy at varying severity, Type I error rate, Spearman correlation with drift severity, detection latency

### 4. Code to Adapt/Reuse
- **DriftLens** (code/driftlens/): Reuse drift simulation pipeline, evaluation framework, AG News/20 Newsgroups setup
- **Alibi Detect** (code/alibi-detect/): Use for MMD, KS, LSDD, CVM baselines
- **Ripser.py** (code/ripser/): Core PH computation for our method
- **Persim** (code/persim/): Wasserstein/bottleneck distances between persistence diagrams
- **Giotto-TDA** (code/giotto-tda/): Alternative TDA pipeline with sklearn integration

### 5. Proposed TDA Pipeline
```
Text → Embedding (BERT/sentence-transformer) → Dimension Reduction (PCA/MRL prefix)
    → Vietoris-Rips Filtration (ripser) → Persistence Diagram
    → Compare ref vs window diagrams (persim Wasserstein distance)
    → Permutation test for significance → Drift decision
```

### 6. Key Experiment: Centroid-Preserving Drift
This is the critical differentiating experiment:
- **Subtopic reweighting**: Change proportion of subtopics within a class without changing overall class distribution
- **Cluster reorganization**: Merge/split semantic clusters while preserving mean
- **Style perturbation**: Paraphrase texts to change embedding geometry without topic change
- TDA should detect these; conventional methods (centroid shift, FDD) should miss them
