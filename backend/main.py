# backend/main.py
# FastAPI endpoint: text → embedding → neighbors (384D) → uncertainty → projection (2D)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pickle
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MAX_TEXT_LENGTH = 500

# ============================================================================
# LOAD ARTIFACTS (ONCE AT STARTUP)
# ============================================================================

print("Loading artifacts...")

with open(ARTIFACTS_DIR / "corpus_data.json", "r") as f:
    corpus_data = json.load(f)

corpus_samples = corpus_data["samples"]
corpus_labels = corpus_data["labels"]
corpus_ids = corpus_data["ids"]
corpus_2d = np.array(corpus_data["positions_2d"])

corpus_embeddings = np.load(ARTIFACTS_DIR / "corpus_embeddings_384d.npy")

with open(ARTIFACTS_DIR / "umap_reducer.pkl", "rb") as f:
    umap_reducer = pickle.load(f)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print(f"✅ Loaded {len(corpus_samples)} corpus samples")
print("✅ Embedding model ready")

# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(title="Model X-Ray API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# SCHEMAS
# ============================================================================

class ProjectRequest(BaseModel):
    text: str

class Neighbor(BaseModel):
    id: int
    text: str
    label_hint: str
    distance_384d: float
    x: float
    y: float

class ProjectResponse(BaseModel):
    user_position: dict
    neighbors: list[Neighbor]
    uncertainty: float
    metadata: dict

# ============================================================================
# CORE LOGIC
# ============================================================================

def compute_neighbors_384d(embedding: np.ndarray, k: int = 5):
    similarities = cosine_similarity([embedding], corpus_embeddings)[0]
    top_indices = np.argsort(similarities)[-k:][::-1]

    return [
        {
            "index": int(idx),
            "distance": float(1.0 - similarities[idx])
        }
        for idx in top_indices
    ]

def compute_uncertainty(embedding: np.ndarray, k: int = 10):
    similarities = cosine_similarity([embedding], corpus_embeddings)[0]
    top_indices = np.argsort(similarities)[-k:][::-1]

    labels = [corpus_labels[idx] for idx in top_indices]
    unique_labels = len(set(labels))

    return (unique_labels - 1) / (k - 1) if k > 1 else 0.0

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.post("/project", response_model=ProjectResponse)
async def project_text(request: ProjectRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Text too long. Limit to {MAX_TEXT_LENGTH} characters."
        )

    # 1. Embed text (MATCH DAY-1: no normalization)
    user_embedding = embedding_model.encode(
        [text],
        normalize_embeddings=False,
        convert_to_numpy=True
    )[0]

    # 2. Semantic neighbors in 384D
    neighbors_384d = compute_neighbors_384d(user_embedding, k=5)

    # 3. Uncertainty via label disagreement
    uncertainty = compute_uncertainty(user_embedding, k=10)

    # 4. Project to 2D (phenomenological space)
    user_2d = umap_reducer.transform([user_embedding])[0]

    neighbors_response = []
    for n in neighbors_384d:
        idx = n["index"]
        neighbors_response.append(
            Neighbor(
                id=corpus_ids[idx],
                text=corpus_samples[idx],
                label_hint=corpus_labels[idx],
                distance_384d=n["distance"],
                x=float(corpus_2d[idx][0]),
                y=float(corpus_2d[idx][1]),
            )
        )

    return ProjectResponse(
        user_position={
            "x": float(user_2d[0]),
            "y": float(user_2d[1]),
        },
        neighbors=neighbors_response,
        uncertainty=float(uncertainty),
        metadata={
            "text_length": len(text),
            "embedding_model": "all-MiniLM-L6-v2",
        },
    )

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "corpus_size": len(corpus_samples),
        "model": "all-MiniLM-L6-v2",
    }

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
