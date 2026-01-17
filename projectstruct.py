from pathlib import Path

# Root directory
ROOT = Path("model-xray")

# Directory structure
DIRS = [
    ROOT,
    ROOT / "docs",
    ROOT / "data",
    ROOT / "artifacts",
    ROOT / "scripts",
    ROOT / "backend",
    ROOT / "frontend",
    ROOT / "frontend" / "src",
    ROOT / "frontend" / "src" / "components",
    ROOT / "frontend" / "src" / "utils",
    ROOT / "frontend" / "public",
    ROOT / "tests",
]

# Files to create
FILES = [
    ROOT / "README.md",
    ROOT / "ARCHITECTURE.md",
    ROOT / ".gitignore",
    ROOT / "requirements.txt",

    ROOT / "docs" / "day-by-day.md",
    ROOT / "docs" / "decisions.md",
    ROOT / "docs" / "validation.md",

    ROOT / "data" / ".gitkeep",
    ROOT / "data" / "README.md",
    ROOT / "data" / "goemotions.csv",  # placeholder, gitignored

    ROOT / "artifacts" / ".gitkeep",
    ROOT / "artifacts" / "corpus_embeddings_384d.npy",
    ROOT / "artifacts" / "umap_reducer.pkl",
    ROOT / "artifacts" / "corpus_data.json",

    ROOT / "scripts" / "day1_corpus_prep.py",
    ROOT / "scripts" / "day3_backend.py",
    ROOT / "scripts" / "validate_neighbors.py",

    ROOT / "backend" / "main.py",
    ROOT / "backend" / "models.py",
    ROOT / "backend" / "projection.py",
    ROOT / "backend" / "requirements.txt",

    ROOT / "frontend" / "package.json",
    ROOT / "frontend" / "src" / "App.jsx",
    ROOT / "frontend" / "src" / "components" / "Canvas.jsx",
    ROOT / "frontend" / "src" / "components" / "NeighborCards.jsx",
    ROOT / "frontend" / "src" / "components" / "InputField.jsx",
    ROOT / "frontend" / "src" / "utils" / "animation.js",

    ROOT / "tests" / "test_neighbor_preservation.py",
    ROOT / "tests" / "test_uncertainty.py",
]

def main():
    for d in DIRS:
        d.mkdir(parents=True, exist_ok=True)

    for f in FILES:
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            f.touch()

    print("✅ model-xray project structure created successfully.")

if __name__ == "__main__":
    main()
