import umap
import numpy as np
from pathlib import Path
import joblib

RANDOM_STATE = 42

# %% Path resolution
CWD = Path(__file__).resolve().parent if "__file__" in locals() else Path.cwd()
PRJ = CWD.parent if CWD.name == "src" else CWD
OUTPUT_DIR = PRJ / "outputs"

X_svd = np.load(OUTPUT_DIR / "embeddings_svd.npy")

reducer = umap.UMAP(
    n_components=20,
    metric="cosine",
    # random_state=RANDOM_STATE,  # Random state disallows parallelization, so we skip it for now
    low_memory=True,
    verbose=True,
)
X_umap = reducer.fit_transform(X_svd)


np.save(OUTPUT_DIR / "embeddings_umap.npy", X_umap)
joblib.dump(reducer, OUTPUT_DIR / "umap.pkl")
