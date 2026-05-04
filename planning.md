# Research Plan: Topological Drift Detection for LLM Embedding Streams

## Motivation & Novelty Assessment

### Why This Research Matters
Deployed ML systems experience distribution drift in their input streams, degrading performance silently. Current drift detectors (MMD, Fréchet distance, centroid shift) rely on low-order statistics (means, covariances, kernel embeddings) and fail when drift preserves these statistics but alters the geometric/topological structure of the data — e.g., subtopic reweighting within a class, style shifts, or cluster reorganization. Persistent homology captures higher-order structural features (connected components, loops, voids) that these methods miss.

### Gap in Existing Work
Based on the literature review: (1) No existing work applies persistent homology to drift detection in LLM embedding streams. (2) All current methods capture only low-order statistics. (3) Centroid-preserving drifts are severely undertested — DriftLens and Amazon's MMD pipeline primarily test new-class injection. (4) Prior version of this work used only 1 dataset, 1 model, and trivially separable drifts.

### Our Novel Contribution
A multi-dataset, multi-model comparative study showing when TDA-based drift detection outperforms conventional methods, specifically on centroid-preserving drifts. We provide rigorous ablations, proper statistical testing (AUC with CIs, permutation tests), FPR calibration, and complete runtime accounting — addressing all peer review criticisms of the prior version.

### Experiment Justification
- **Exp 1 (Abrupt topic drift)**: Standard benchmark for comparability with prior work
- **Exp 2 (Gradual topic drift)**: Tests detection sensitivity vs delay tradeoff
- **Exp 3 (Domain/source shift)**: Tests cross-domain generalization
- **Exp 4 (Subtopic reweighting)**: KEY — centroid-preserving drift where TDA should excel
- **Exp 5 (Style perturbation)**: KEY — preserves both centroid and covariance approximately
- **Exp 6 (Geometric reorganization)**: KEY — synthetic topology-only drift for TDA advantage
- **Exp 7 (No-drift control)**: FPR calibration and null distribution estimation

## Research Question
Can persistent-homology-based summaries detect distribution drift in LLM embedding streams more sensitively than conventional detectors, specifically for centroid-preserving drifts?

## Hypothesis Decomposition
- H1: TDA methods achieve higher AUC than classical baselines on centroid-preserving drifts
- H2: Classical baselines (centroid shift, MMD) match or beat TDA on trivial topic drifts
- H3: TDA advantage is robust across datasets (AG News, 20 Newsgroups) and models (MiniLM-L6, MiniLM-L3)
- H4: TDA methods have higher computational cost but the cost is bounded and practical

## Proposed Methodology

### Datasets
1. **AG News** (4 classes, 120K samples) — embedded with 2 models
2. **20 Newsgroups** (20 classes, ~18K samples) — embedded with 2 models

### Embedding Models
1. `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
2. `sentence-transformers/paraphrase-MiniLM-L3-v2` (384-dim)

### Drift Scenarios (7 per dataset)
1. Abrupt topic: Switch from class A to class B at drift point
2. Gradual topic: Linear interpolation of class proportions over 5 windows
3. Domain shift: For 20NG, shift between related newsgroups (e.g., comp.* → sci.*)
4. Subtopic reweighting: Change proportions within a class (e.g., AG News "Sports" subtopics)
5. Style perturbation: Synonym replacement via nlpaug on post-drift windows
6. Geometric reorganization: Centroid-preserving permutation of cluster assignments
7. No-drift control: Same distribution throughout

### Methods
**Classical baselines**: Centroid shift (L2), Covariance shift (Frobenius), MMD (RBF), Energy distance, kNN distance (k=5), C2ST (logistic regression)

**TDA methods**: Persistence entropy H0/H1, Wasserstein distance H0/H1, Betti curve distance, Persistence landscapes (L2 on first 3), PHD

### Evaluation
- Primary metric: AUC with 95% CI across 5 seeds
- FPR calibration: 95th percentile threshold on 10 reference windows, report realized FPR
- Detection delay: Windows from onset to first alarm
- Runtime: End-to-end per-window cost including diagram computation
- Permutation tests: 1000 permutations for synthetic experiments

### Ablations
- Window size: {50, 100, 200, 400}
- TDA subsample: {40, 80, 160}
- PCA dims: {20, 50, 100, raw}

### Timeline
- Phase 1 (Planning): 15 min ✓
- Phase 2 (Embedding + setup): 30 min
- Phase 3 (Implementation): 60 min
- Phase 4 (Experiments): 60 min
- Phase 5 (Analysis + figures): 30 min
- Phase 6 (Documentation): 20 min
- Buffer: 25 min

## Success Criteria
- Experiments on 2 datasets × 2 models
- ≥2 centroid-preserving drift scenarios
- Energy distance and C2ST baselines included
- Persistence landscapes included
- Full ablation grid
- AUC with 95% CI
- FPR calibration documented
- Runtime breakdown reported
- Permutation tests for synthetic experiments
- 5 random seeds
