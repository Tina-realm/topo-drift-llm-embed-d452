# Topological Drift Detection for LLM Embedding Streams

Multi-dataset evaluation of persistent-homology-based drift detection vs. conventional baselines, with rigorous ablation studies and statistical testing.

## Key Findings

- **Wasserstein H0 distance on persistence diagrams achieves AUC = 0.858** on geometric reorganization drift, significantly outperforming the best classical baseline (MMD-RBF, 0.782; p < 0.001)
- **TDA advantage is scenario-specific**: Classical methods remain superior for subtopic reweighting (covariance shift AUC = 0.740 vs best TDA 0.641)
- **TDA is computationally feasible**: 37-45 ms per window end-to-end, faster than C2ST (133 ms)
- **Optimal TDA hyperparameters**: window size 50-100, subsample ≥100, PCA dim 20
- **All results reproduced across 5 seeds** with 95% confidence intervals

## Experimental Setup

- **Datasets**: AG News (4-class), 20 Newsgroups (20-class)
- **Embedding models**: all-MiniLM-L6-v2, paraphrase-MiniLM-L3-v2
- **7 drift scenarios**: abrupt/gradual topic, domain shift, subtopic reweighting, style perturbation, geometric reorganization, no-drift control
- **14 methods**: 6 classical baselines + 8 TDA features
- **Ablations**: window size {50,100,200,400} × subsample {40,80,160} × PCA {20,50,100,raw}

## Reproducing Results

```bash
# Setup
uv venv && source .venv/bin/activate
uv add numpy pandas scikit-learn scipy matplotlib seaborn sentence-transformers torch ripser persim tqdm nlpaug datasets

# Run embeddings (cached after first run)
python src/embed.py

# Run main experiments (~18 min on CPU)
python src/run_experiments.py

# Run ablation (~35 min on CPU)
python src/run_ablation.py

# Generate figures
python src/visualize.py
```

## File Structure

```
├── REPORT.md              # Full research report with results
├── planning.md            # Experimental design and rationale
├── src/
│   ├── embed.py           # Embedding pipeline (2 datasets × 2 models)
│   ├── drift_scenarios.py # 7 drift scenario generators
│   ├── methods.py         # 14 drift detection methods
│   ├── run_experiments.py # Main experiment runner
│   ├── run_ablation.py    # Ablation study runner
│   └── visualize.py       # Figure generation
├── results/               # CSV/JSON experiment outputs
├── figures/               # PNG visualizations
├── embeddings/            # Cached embeddings (npz)
├── literature_review.md   # Background literature synthesis
└── resources.md           # Catalog of resources used
```

## Full Details

See [REPORT.md](REPORT.md) for comprehensive analysis, tables, and discussion.
