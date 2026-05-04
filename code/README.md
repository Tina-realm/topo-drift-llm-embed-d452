# Cloned Repositories

## 1. MMDEW Change Detector
- **URL**: https://github.com/FlopsKa/mmdew-change-detector
- **Purpose**: Online change detection using MMD with exponential windows (O(log²t) runtime)
- **Location**: code/mmdew/
- **Key files**: Python package implementing the MMDEW algorithm
- **Notes**: Primary MMD baseline. Uses Gaussian RBF kernel with median heuristic. Parameters: α∈{0.001,0.01,0.1,0.2}.
- **Paper**: Kalinke et al. 2022 (arXiv:2205.12706)

## 2. DriftLens
- **URL**: https://github.com/grecosalvatore/drift-lens
- **Purpose**: Unsupervised drift detection via Fréchet distance on Gaussian-modeled embeddings
- **Location**: code/driftlens/
- **Key files**: Main framework with per-batch and per-label drift detection
- **Notes**: State-of-the-art baseline. Tests on AG News and 20 Newsgroups. Outperforms MMD/KS/LSDD/CVM in 15/17 use cases.
- **Paper**: Greco et al. 2024 (arXiv:2406.17813)

## 3. Alibi Detect
- **URL**: https://github.com/SeldonIO/alibi-detect
- **Purpose**: Library for outlier, adversarial, and drift detection (implements MMD, KS, LSDD, CVM detectors)
- **Location**: code/alibi-detect/
- **Key files**: `alibi_detect/cd/` — drift detection implementations
- **Notes**: Used by DriftLens as baseline implementations. Well-maintained, production-ready.

## 4. Giotto-TDA
- **URL**: https://github.com/giotto-ai/giotto-tda
- **Purpose**: Comprehensive TDA library with scikit-learn interface
- **Location**: code/giotto-tda/
- **Key files**: Persistent homology, diagram distances, Betti curves, persistence entropy
- **Notes**: Provides VietorisRipsPersistence, PersistenceEntropy, BettiCurve, and more. Integrates with sklearn pipelines.

## 5. Ripser.py
- **URL**: https://github.com/scikit-tda/ripser.py
- **Purpose**: Fast Vietoris-Rips persistent homology computation
- **Location**: code/ripser/
- **Key files**: Python wrapper around Ripser C++ library
- **Notes**: Fastest option for computing persistence diagrams on point clouds. Returns birth-death pairs for H0, H1, etc.

## 6. Persim
- **URL**: https://github.com/scikit-tda/persim
- **Purpose**: Persistence diagram distances and visualization
- **Location**: code/persim/
- **Key files**: Wasserstein distance, bottleneck distance, sliced Wasserstein distance between persistence diagrams
- **Notes**: Essential for comparing persistence diagrams between reference and window distributions. Sliced Wasserstein is fast and stable.
