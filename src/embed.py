"""Embedding pipeline: load datasets, embed with 2 models, cache to disk.
Uses subsets for CPU feasibility (5000 samples per dataset).
"""
import os
import numpy as np
from pathlib import Path

EMBED_DIR = Path("/workspaces/topo-drift-llm-embed-d452/embeddings")
EMBED_DIR.mkdir(exist_ok=True)

# Use smaller/faster models for CPU feasibility
MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-MiniLM-L3-v2",
]
MODEL_SHORT = {
    "sentence-transformers/all-MiniLM-L6-v2": "minilm_l6",
    "sentence-transformers/paraphrase-MiniLM-L3-v2": "minilm_l3",
}

MAX_SAMPLES = 5000  # Per dataset for CPU feasibility


def load_ag_news(max_samples=MAX_SAMPLES):
    """Load AG News dataset subset, return texts and labels."""
    from datasets import load_dataset
    ds = load_dataset("ag_news", split="train")
    # Stratified subset
    texts = ds["text"]
    labels = np.array(ds["label"])
    rng = np.random.default_rng(42)
    indices = []
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        n_per_class = max_samples // len(np.unique(labels))
        chosen = rng.choice(c_idx, min(n_per_class, len(c_idx)), replace=False)
        indices.extend(chosen)
    indices = sorted(indices)
    return [texts[i] for i in indices], labels[indices]


def load_20newsgroups(max_samples=MAX_SAMPLES):
    """Load 20 Newsgroups subset, return texts and labels."""
    from sklearn.datasets import fetch_20newsgroups
    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    texts = data.data
    labels = np.array(data.target)
    rng = np.random.default_rng(42)
    if len(texts) > max_samples:
        indices = rng.choice(len(texts), max_samples, replace=False)
        indices = sorted(indices)
        return [texts[i] for i in indices], labels[indices]
    return texts, labels


def embed_texts(texts, model_name, batch_size=64):
    """Embed texts using sentence-transformers model."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                              normalize_embeddings=True)
    return embeddings.astype(np.float32)


def get_embeddings(dataset_name, model_name):
    """Load cached embeddings or compute and cache them."""
    short = MODEL_SHORT[model_name]
    path = EMBED_DIR / f"{dataset_name}_{short}.npz"

    if path.exists():
        data = np.load(path)
        return data["embeddings"], data["labels"]

    print(f"Computing embeddings: {dataset_name} x {model_name}")
    if dataset_name == "ag_news":
        texts, labels = load_ag_news()
    elif dataset_name == "20newsgroups":
        texts, labels = load_20newsgroups()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    print(f"  Texts loaded: {len(texts)}")
    embeddings = embed_texts(texts, model_name)
    np.savez_compressed(str(path), embeddings=embeddings, labels=labels)
    print(f"  Saved to {path} — shape {embeddings.shape}")
    return embeddings, labels


if __name__ == "__main__":
    for ds in ["ag_news", "20newsgroups"]:
        for model in MODELS:
            emb, lab = get_embeddings(ds, model)
            print(f"{ds} x {MODEL_SHORT[model]}: {emb.shape}, labels unique: {len(np.unique(lab))}")
