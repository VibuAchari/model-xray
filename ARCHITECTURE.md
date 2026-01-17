# Architecture

## Core Principle

**Automation automates explanation, not action.**

This is not a decision-support tool. It's an AI literacy experience that makes vectorization, similarity, and uncertainty **felt**.

## Critical Design Decisions

### 1. Neighbor Selection: 384D → 2D (Not 2D → 2D)

**Decision:** Neighbors are selected in embedding space (384D cosine similarity), then rendered in projection space (2D).

**Why:** 
- 2D is a lossy projection artifact
- Selecting neighbors in 2D risks false semantic proximity
- Users must see **true** semantic neighbors, even if they appear visually distant

**Validation:** Neighbor preservation rate >70% (384D neighbors overlap with 2D neighbors)

---

### 2. Uncertainty: Local Label Disagreement

**Decision:** Uncertainty = (unique labels among 10 nearest neighbors - 1) / 9

**Why:**
- Maps to semantic ambiguity, not numerical indecision
- Dataset-grounded (GoEmotions is multi-label)
- Explains "conflicted valleys" without explicit labels

**Not used:**
- Softmax entropy (requires classification head)
- Margin to decision boundary (no boundary exists)
- Distance to cluster center (arbitrary)

---

### 3. Aesthetic: Archaeological, Not Clinical

**Decision:** Imperfect motion, organic textures, no grid, Bezier curves

**Why:**
- "You appeared here" (discovery) vs "You are here" (measurement)
- Prevents evaluative feeling
- Preserves sense of wonder

**Avoided:**
- HUD overlays
- Cartesian grids  
- Perfect geometric shapes
- Cold clinical palettes

---

### 4. Corpus: Stratified GoEmotions, Linguistically Subtle

**Decision:** 20 emotions × 50 samples, preferring samples without explicit emotion words

**Why:**
- Prevents label leakage through neighbor text
- Users learn from geometry, not reverse-engineering labels
- More interesting semantic space (ambiguity lives here)

---

### 5. No Optimization Framing

**Decision:** No "improve your score," no "sound more positive," no gamification

**Why:**
- This is introspection, not performance
- Users should explore uncertainty, not avoid it
- The goal is literacy, not manipulation

---

## Tech Stack Rationale

| Choice | Reason |
|--------|--------|
| GoEmotions | Pre-labeled, diverse, real human text |
| MiniLM-L6-v2 | Fast, local, 384D (good for cosine similarity) |
| Parametric UMAP | Enables runtime projection of new points |
| FastAPI | Async, fast, typed (Python interop with UMAP/embeddings) |
| Canvas (not Three.js) | 2D sufficient, 3D adds complexity without insight |
| No WebSockets | Debounced REST feels live enough for V1 |

---

## What This Is Not

- ❌ Sentiment classifier with visualization
- ❌ Model debugging tool for engineers  
- ❌ SHAP/LIME explainability wrapper
- ❌ Optimization playground

## What This Is

✅ AI phenomenology: making representation experiential  
✅ Literacy tool: teaching how models "see" without pedagogy  
✅ Introspection system: revealing the space between labels

---

## Expansion Path (Post-V1)

1. **Latent City** (Chapter 2): Navigate the full space, not just your position
2. **Multi-model toggle**: See how different embeddings place you differently
3. **Uncertainty fog**: Visual density maps of model confidence
4. **Literature corpus**: Add Kafka, philosophy, poetry as reference anchors