# corpus_prep.py
# Lock: GoEmotions → 384D embeddings → UMAP (non-parametric) → validation
# Validation uses trustworthiness (correct for UMAP)

import os
import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import umap
from sentence_transformers import SentenceTransformer
from sklearn.manifold import trustworthiness

# =============================================================================
# PATH SETUP
# =============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
DOCS_DIR = os.path.join(BASE_DIR, "docs")

os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

print("=" * 70)
print("DAY 1: CORPUS PREPARATION")
print("=" * 70)

# =============================================================================
# 1. LOAD GOEMOTIONS
# =============================================================================

print("\n[1/6] Loading GoEmotions...")

TARGET_EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disgust", "fear", "gratitude", "grief", "joy",
    "love", "nervousness", "optimism", "pride", "sadness"
]

csv_path = os.path.join(DATA_DIR, "goemotions.csv")

try:
    df = pd.read_csv(csv_path)
    print("   Loaded from CSV")
except Exception:
    print("   CSV not usable. Loading from HuggingFace...")
    from datasets import load_dataset
    dataset = load_dataset("go_emotions", split="train")
    df = pd.DataFrame(dataset)

    labels = dataset.features["labels"].feature.names
    df["emotions"] = df["labels"].apply(
        lambda xs: ",".join(labels[i] for i in xs) if len(xs) else None
    )
    print("   Loaded from HuggingFace")

print(f"   Total samples: {len(df)}")

# =============================================================================
# 2. COLLAPSE TO PRIMARY EMOTION
# =============================================================================

def get_primary_emotion(emotion_str):
    if pd.isna(emotion_str):
        return None
    for e in emotion_str.split(","):
        e = e.strip()
        if e in TARGET_EMOTIONS:
            return e
    return None

df["primary_emotion"] = df["emotions"].apply(get_primary_emotion)
df = df.dropna(subset=["primary_emotion"])

print(f"   Samples with target emotions: {len(df)}")

# =============================================================================
# 3. STRATIFIED SAMPLING (SUBTLE LANGUAGE)
# =============================================================================

print("\n[2/6] Stratified sampling...")

EXPLICIT_WORDS = {
    "happy", "sad", "angry", "scared", "disgusted", "surprised",
    "joy", "fear", "anger", "sadness", "disgust"
}

def is_subtle(text):
    return len(set(text.lower().split()) & EXPLICIT_WORDS) == 0

corpus_samples = []
corpus_labels = []

for emotion in TARGET_EMOTIONS:
    emo_df = df[df["primary_emotion"] == emotion]

    subtle = emo_df[emo_df["text"].apply(is_subtle)]
    explicit = emo_df[~emo_df["text"].apply(is_subtle)]

    n_subtle = min(40, len(subtle))
    n_explicit = min(10, len(explicit))

    selected = pd.concat([
        subtle.sample(n=n_subtle, random_state=42) if n_subtle else pd.DataFrame(),
        explicit.sample(n=n_explicit, random_state=42) if n_explicit else pd.DataFrame()
    ])

    corpus_samples.extend(selected["text"].tolist())
    corpus_labels.extend([emotion] * len(selected))

    print(f"   {emotion:15s}: {len(selected):2d} samples")

print(f"\n   Total corpus size: {len(corpus_samples)}")

# =============================================================================
# 4. EMBEDDINGS (NO NORMALIZATION)
# =============================================================================

print("\n[3/6] Generating embeddings...")

model = SentenceTransformer("all-MiniLM-L6-v2")

corpus_embeddings = model.encode(
    corpus_samples,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=False
)

assert corpus_embeddings.shape[1] == 384

np.save(
    os.path.join(ARTIFACTS_DIR, "corpus_embeddings_384d.npy"),
    corpus_embeddings
)

print("   Embeddings saved")

# =============================================================================
# 5. UMAP PROJECTION
# =============================================================================

print("\n[4/6] Training UMAP...")

UMAP_PARAMS = {
    "n_neighbors": 50,
    "min_dist": 0.0,
    "n_components": 2,
    "metric": "cosine",
    "random_state": 42,
}

reducer = umap.UMAP(**UMAP_PARAMS)
corpus_2d = reducer.fit_transform(corpus_embeddings)

print(f"   Projection shape: {corpus_2d.shape}")
print(f"   X range: [{corpus_2d[:,0].min():.2f}, {corpus_2d[:,0].max():.2f}]")
print(f"   Y range: [{corpus_2d[:,1].min():.2f}, {corpus_2d[:,1].max():.2f}]")

with open(os.path.join(ARTIFACTS_DIR, "umap_reducer.pkl"), "wb") as f:
    pickle.dump(reducer, f)

# =============================================================================
# 6. VALIDATION (TRUSTWORTHINESS)
# =============================================================================

print("\n[5/6] Validating projection quality...")

tw = trustworthiness(
    corpus_embeddings,
    corpus_2d,
    n_neighbors=5,
    metric="euclidean"
)

print(f"   Trustworthiness@5: {tw:.3f}")

VALIDATION_STATUS = (
    "PASS" if tw >= 0.75 else
    "REVIEW" if tw >= 0.65 else
    "FAIL"
)

# =============================================================================
# 7. EXPORT ARTIFACTS
# =============================================================================

print("\n[6/6] Exporting artifacts...")

corpus_data = {
    "samples": corpus_samples,
    "labels": corpus_labels,
    "ids": list(range(len(corpus_samples))),
    "positions_2d": corpus_2d.tolist(),
    "metadata": {
        "n_samples": len(corpus_samples),
        "emotions": TARGET_EMOTIONS,
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dim": 384,
        "umap_params": UMAP_PARAMS,
        "validation": {
            "metric": "trustworthiness@5",
            "value": float(tw),
            "status": VALIDATION_STATUS,
        },
        "label_distribution": dict(Counter(corpus_labels)),
    }
}

with open(
    os.path.join(ARTIFACTS_DIR, "corpus_data.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(corpus_data, f, indent=2)

validation_report = f"""
# Validation Report — Day 1

Date: {pd.Timestamp.now()}

## Projection Quality

Metric: Trustworthiness@5  
Value: {tw:.3f}  
Status: {VALIDATION_STATUS}

Interpretation:
- ≥0.85 : Excellent
- 0.75–0.85 : Good
- 0.65–0.75 : Acceptable for exploratory semantic maps
- <0.65 : Review needed

## Notes

UMAP does not preserve exact k-nearest neighbors.
Trustworthiness measures whether close neighbors in 2D
were also close in high-dimensional space.

This metric aligns with UMAP’s theoretical guarantees.
"""

with open(
    os.path.join(DOCS_DIR, "validation.md"),
    "w",
    encoding="utf-8"
) as f:
    f.write(validation_report)

# =============================================================================
# SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("DAY 1 COMPLETE")
print("=" * 70)
print(f"Corpus size:        {len(corpus_samples)}")
print(f"Trustworthiness@5:  {tw:.3f}")
print(f"Validation status:  {VALIDATION_STATUS}")
print(f"Artifacts written to: {ARTIFACTS_DIR}")
print("=" * 70)
