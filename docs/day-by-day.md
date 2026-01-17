# Day-by-Day Build Log

## Day 1: Corpus Preparation

**Date:** [Today's date]

**Goal:** Load GoEmotions, generate embeddings, train Parametric UMAP, validate neighbor preservation.

### Tasks Completed
- [ ] GoEmotions loaded and stratified (20 emotions × 50 samples)
- [ ] Embeddings generated (384D, all-MiniLM-L6-v2)
- [ ] Parametric UMAP trained (n_neighbors=15, min_dist=0.1)
- [ ] Neighbor preservation validated (target: >70%)
- [ ] Artifacts exported

### Metrics
- Corpus size: [TBD]
- Neighbor preservation: [TBD]%
- Label distribution: [TBD]

### Decisions Made
- Filtered for linguistically subtle samples (avoid explicit emotion words)
- Used cosine metric for UMAP (matches embedding space)

### Blockers
- None

---

## Day 3-5: FastAPI Backend

**Goal:** Build `/project` endpoint that returns user position, neighbors, uncertainty.

### Tasks
- [ ] Endpoint: `POST /project` (text → x, y, neighbors, uncertainty)
- [ ] Neighbor selection in 384D
- [ ] Uncertainty computation (label disagreement)
- [ ] Response time <100ms

### Checkpoint (Day 5)
- [ ] `curl` test succeeds
- [ ] Returns valid JSON with all fields

---

## Day 6-8: React Frontend

**Goal:** Dual-layer canvas, staggered animations, archaeological aesthetic.

### Tasks
- [ ] Static canvas (1000 corpus dots, rendered once)
- [ ] Dynamic canvas (user dot + 5 neighbors + lines)
- [ ] Debounced input (300ms)
- [ ] Staggered card animation (distance-based delay)
- [ ] Uncertainty → blur radius

---

## Day 9-10: Polish + Validation

**Goal:** Archaeological aesthetic, litmus test with 3 users.

### Tasks
- [ ] ±2px jitter on corpus dots
- [ ] Bezier curves for connection lines
- [ ] Deep charcoal background + texture
- [ ] User testing (record questions)

### Success Criteria
- [ ] 2/3 users ask "Why am I closer to that?"
- [ ] No one asks "What am I supposed to do?"