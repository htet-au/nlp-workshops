# %%
import polars as pl
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import joblib
from pathlib import Path
from icecream import ic

# %% Path resolution
CWD = Path(__file__).resolve().parent if "__file__" in locals() else Path.cwd()
PRJ = CWD.parent if CWD.name == "src" else CWD
DATA_DIR = PRJ / "data"
MODELS_DIR = PRJ / "models"
OUTPUT_DIR = PRJ / "outputs"

# --- Config ---
N_COMPONENTS_SVD = 100
N_CLUSTERS = 20  # adjust
RANDOM_STATE = 42

# %% Load data
og_lf = pl.scan_csv(
    DATA_DIR / "workshop_km.csv",
    encoding="utf8-lossy",
    has_header=False,
    new_columns=["datetime", "q", "user", "text"],
    schema={
        "datetime": pl.Datetime,
        "q": pl.String,
        "user": pl.String,
        "text": pl.String,
    },
)
n_cols = len(og_lf.collect_schema().names())
n_rows = og_lf.select(pl.len()).collect().item()
ic(n_cols, n_rows)
og_lf.head().collect()

# %% Clustering pipeline
# --- 1. Extract text ---
texts = og_lf.select("text").collect()["text"].to_list()

# --- 2. TF-IDF ---
print("Fitting TF-IDF...")
tfidf = TfidfVectorizer(max_features=50000, min_df=5, max_df=0.95, sublinear_tf=True)
X_tfidf = tfidf.fit_transform(texts)
print(f"TF-IDF shape: {X_tfidf.shape}")

# --- 3. Variance Threshold ---
print("Applying variance threshold...")
vt = VarianceThreshold(threshold=0.0001)
X_vt = vt.fit_transform(X_tfidf)
print(f"After variance threshold: {X_vt.shape}")

# --- 4. SVD (LSA) ---
print("Fitting SVD...")
svd = TruncatedSVD(n_components=N_COMPONENTS_SVD, random_state=RANDOM_STATE)
X_svd = svd.fit_transform(X_vt)
X_svd = normalize(X_svd)
print(f"Explained variance: {svd.explained_variance_ratio_.sum():.3f}")

# Save embeddings and models
np.save(OUTPUT_DIR / "embeddings_svd.npy", X_svd)
joblib.dump(tfidf, OUTPUT_DIR / "tfidf.pkl")
joblib.dump(svd, OUTPUT_DIR / "svd.pkl")
print("Saved models and embeddings")

# %%
