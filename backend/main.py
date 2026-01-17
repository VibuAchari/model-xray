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

# Load artifacts once at startup
print("Loading artifacts...")

# 1. Corpus data
with open(ARTIFACTS_DIR / "corpus_data.json", "r") as f:
    corpus_data = json.load(f)

corpus_samples = corpus_data["samples"]
corpus_labels = corpus_data["labels"]
corpus_ids = corpus_data["ids"]
corpus_2d = np.array(corpus_data["positions_2d"])

# 2. Embeddings (384D)
corpus_embeddings = np.load(ARTIFACTS_DIR / "corpus_embeddings_384d.npy")

# 3. UMAP reducer
with open(ARTIFACTS_DIR / "umap_reducer.pkl", "rb") as f:
    umap_reducer = pickle.load(f)

# 4. Embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

print(f"✅ Loaded {len(corpus_samples)} corpus samples")
print(f"✅ Embedding model ready")

# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(title="Model X-Ray API", version="1.0.0")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# MODELS
# ============================================================================

class ProjectRequest(BaseModel):
    text: str

class Neighbor(BaseModel):
    id: int
    text: str
    emotion: str
    distance_384d: float
    x: float
    y: float

class ProjectResponse(BaseModel):
    user_position: dict  # {x: float, y: float}
    neighbors: list[Neighbor]
    uncertainty: float
    metadata: dict

# ============================================================================
# CORE LOGIC
# ============================================================================

def compute_neighbors_384d(embedding: np.ndarray, k: int = 5):
    """
    Find k nearest neighbors in 384D embedding space using cosine similarity.
    
    Returns: list of (index, distance) tuples
    """
    similarities = cosine_similarity([embedding], corpus_embeddings)[0]
    # Higher similarity = closer, so take top k
    top_indices = np.argsort(similarities)[-k:][::-1]  # Descending order
    
    neighbors = []
    for idx in top_indices:
        neighbors.append({
            "index": int(idx),
            "distance": float(1 - similarities[idx])  # Convert similarity to distance
        })
    
    return neighbors

def compute_uncertainty(embedding: np.ndarray, k: int = 10):
    """
    Compute uncertainty via local label disagreement.
    
    Uncertainty = (unique emotion labels among k-nearest neighbors - 1) / (k - 1)
    
    Returns: float in [0, 1]
    """
    similarities = cosine_similarity([embedding], corpus_embeddings)[0]
    top_indices = np.argsort(similarities)[-k:]
    
    neighbor_labels = [corpus_labels[idx] for idx in top_indices]
    unique_labels = len(set(neighbor_labels))
    
    # Normalize: 1 label = 0.0 (certain), k labels = 1.0 (maximum uncertainty)
    uncertainty = (unique_labels - 1) / (k - 1) if k > 1 else 0.0
    
    return uncertainty

# ============================================================================
# ENDPOINT
# ============================================================================

@app.post("/project", response_model=ProjectResponse)
async def project_text(request: ProjectRequest):
    """
    Project user text into 2D semantic space.
    
    Process:
    1. Embed text in 384D
    2. Find 5 nearest neighbors in 384D (semantic truth)
    3. Compute uncertainty via label disagreement
    4. Project user embedding to 2D
    5. Return user position, neighbors (with their 2D positions), uncertainty
    """
    
    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    # 1. Embed user text
    user_embedding = embedding_model.encode(
        [request.text],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0]
    
    # 2. Find neighbors in 384D (semantic space)
    neighbors_384d = compute_neighbors_384d(user_embedding, k=5)
    
    # 3. Compute uncertainty
    uncertainty = compute_uncertainty(user_embedding, k=10)
    
    # 4. Project to 2D
    user_2d = umap_reducer.transform([user_embedding])[0]
    
    # 5. Build response
    neighbors_response = []
    for n in neighbors_384d:
        idx = n["index"]
        neighbors_response.append(Neighbor(
            id=corpus_ids[idx],
            text=corpus_samples[idx],
            emotion=corpus_labels[idx],
            distance_384d=n["distance"],
            x=float(corpus_2d[idx][0]),
            y=float(corpus_2d[idx][1])
        ))
    
    return ProjectResponse(
        user_position={
            "x": float(user_2d[0]),
            "y": float(user_2d[1])
        },
        neighbors=neighbors_response,
        uncertainty=float(uncertainty),
        metadata={
            "text_length": len(request.text),
            "embedding_model": "all-MiniLM-L6-v2"
        }
    )

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "corpus_size": len(corpus_samples),
        "model": "all-MiniLM-L6-v2"
    }

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)