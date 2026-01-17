# Model X-Ray

**"How AI Sees You" — An interactive AI introspection system**

## What This Is

A web application that reveals how machine learning models represent human language in geometric space. Type a sentence and see where you land among 1,000 emotion-labeled samples from real human conversations.

Not sentiment analysis. Not optimization. **Phenomenology.**

## The Core Insight

You are not judged by what you say — but by where you land in a space you never see.

## Technical Stack

- **Corpus:** GoEmotions (1,000 stratified samples, 20 emotions)
- **Embeddings:** all-MiniLM-L6-v2 (384D)
- **Projection:** Parametric UMAP (2D)
- **Backend:** FastAPI
- **Frontend:** React + Canvas API
- **Aesthetic:** Archaeological (dark, monochrome + teal, textured)

## Build Log

See [`docs/day-by-day.md`](docs/day-by-day.md) for detailed progress.

## Key Architectural Decisions

- **Neighbor selection in 384D, rendering in 2D** (preserves semantic truth)
- **Uncertainty via local label disagreement** (not entropy or margins)
- **No explicit labels shown** (geometry teaches, not pedagogy)

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for full rationale.

## Running Locally

### Backend
```bash
cd backend
pip install -r requirements.txt
python main.py
```

### Frontend
```bash
cd frontend
npm install
npm start
```

## License

MIT# Model Xray — Emotional Manifold Explorer

This project constructs a validated emotional embedding manifold using the GoEmotions dataset.

## Pipeline
1. Stratified emotional corpus selection (975 samples, subtle language)
2. Sentence-level embeddings (all-MiniLM-L6-v2, 384D)
3. UMAP projection to 2D (cosine metric)
4. Projection quality validated using Trustworthiness@k

## Validation
- Trustworthiness@5 ≈ 0.86  
- Indicates strong local neighborhood preservation  
- Suitable for semantic exploration and nearest-neighbor lookup

## Structure
- `scripts/` — data preparation and embedding pipeline
- `artifacts/` — generated outputs (large files gitignored)
- `docs/` — validation report

## Notes
UMAP does not preserve exact k-nearest neighbors.  
Projection quality is evaluated using Trustworthiness@k, not raw neighbor overlap.
