
# Validation Report — Day 1

Date: 2026-01-17 19:46:06.964128

## Projection Quality

Metric: Trustworthiness@5  
Value: 0.860  
Status: PASS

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
