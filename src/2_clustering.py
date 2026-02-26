# %%
import polars as pl
import numpy as np
import joblib
from sklearn.cluster import MiniBatchKMeans, AgglomerativeClustering
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import scipy.cluster.hierarchy as sch
from pathlib import Path

# %% Path resolution
CWD = Path(__file__).resolve().parent if "__file__" in locals() else Path.cwd()
PRJ = CWD.parent if CWD.name == "src" else CWD
OUTPUT_DIR = PRJ / "outputs"

# %% --- Load ---
X_svd = np.load(OUTPUT_DIR / "embeddings_svd.npy")
X_umap = np.load(OUTPUT_DIR / "embeddings_umap.npy")
# results = pl.read_parquet(OUTPUT_DIR / "cluster_results.parquet")

N_CLUSTERS = 20
RANDOM_STATE = 42

# %% --- KMeans (already done, but redo cleanly) ---
print("KMeans on SVD...")
kmeans_svd = MiniBatchKMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    batch_size=10000,
    verbose=True,
)
labels_kmeans_svd = kmeans_svd.fit_predict(X_svd)
np.save(OUTPUT_DIR / "labels_kmeans_svd", labels_kmeans_svd)
print("Saved KMeans SVD labels.")

# %% --- KMeans on UMAP ---
print("KMeans on UMAP...")
kmeans_umap = MiniBatchKMeans(
    n_clusters=N_CLUSTERS,
    random_state=RANDOM_STATE,
    batch_size=10000,
    verbose=True,
)
labels_kmeans_umap = kmeans_umap.fit_predict(X_umap)
np.save(OUTPUT_DIR / "labels_kmeans_umap", labels_kmeans_umap)
print("Saved KMeans UMAP labels.")

# %% --- Hierarchical (sample — too expensive on 1M rows) ---
SAMPLE_N = 10000
idx = np.random.choice(len(X_svd), SAMPLE_N, replace=False)

print("Hierarchical on SVD sample...")
agg_svd = AgglomerativeClustering(
    n_clusters=N_CLUSTERS,
    metric="euclidean",  # cosine cannot be used when X contains zero vectors
    linkage="average",
)
labels_agg_svd = agg_svd.fit_predict(X_svd[idx])
np.save(OUTPUT_DIR / "labels_agg_svd", labels_agg_svd)
print("Saved Hierarchical SVD labels.")

# %% --- Hierarchical on UMAP sample ---
print("Hierarchical on UMAP sample...")
agg_umap = AgglomerativeClustering(
    n_clusters=N_CLUSTERS,
    metric="euclidean",
    linkage="ward",
)
labels_agg_umap = agg_umap.fit_predict(X_umap[idx])
np.save(OUTPUT_DIR / "labels_agg_svd", labels_agg_svd)
np.save(OUTPUT_DIR / "labels_agg_umap", labels_agg_umap)
print("Saved Hierarchical labels.")

# %% --- Silhouette scores (sampled) ---
sample_idx = np.random.choice(len(X_svd), 5000, replace=False)
scores = {
    "kmeans_svd": silhouette_score(X_svd[sample_idx], labels_kmeans_svd[sample_idx]),
    "kmeans_umap": silhouette_score(X_umap[sample_idx], labels_kmeans_umap[sample_idx]),
    "agg_svd": silhouette_score(X_svd[idx], labels_agg_svd),
    "agg_umap": silhouette_score(X_umap[idx], labels_agg_umap),
}
print("\nSilhouette Scores:")
for k, v in scores.items():
    print(f"  {k}: {v:.4f}")

# %% --- Dendrogram (SVD sample) ---
print("Plotting dendrogram...")
DENDOGRAM_SAMPLE_N = 1000
linked = sch.linkage(
    X_umap[idx[:DENDOGRAM_SAMPLE_N]], method="average", metric="cosine"
)
fig, ax = plt.subplots(figsize=(16, 6))
sch.dendrogram(linked, ax=ax, truncate_mode="level", p=5)
ax.set_title(f"Dendrogram (UMAP, {DENDOGRAM_SAMPLE_N} samples)")
plt.tight_layout()
plt.show()
plt.savefig(OUTPUT_DIR / "dendrogram_umap.png")
print("Saved dendrogram.")

# %% --- Save ---
results = results.with_columns(
    [
        pl.Series("cluster_kmeans_svd", labels_kmeans_svd.tolist()),
        pl.Series("cluster_kmeans_umap", labels_kmeans_umap.tolist()),
    ]
)

# Add hierarchical on sampled rows
agg_df = pl.DataFrame(
    {
        "sample_idx": idx.tolist(),
        "cluster_agg_svd": labels_agg_svd.tolist(),
        "cluster_agg_umap": labels_agg_umap.tolist(),
    }
)
agg_df.write_parquet("cluster_hierarchical_sample.parquet")
results.write_parquet("cluster_results.parquet")

joblib.dump(kmeans_svd, "kmeans_svd.pkl")
joblib.dump(kmeans_umap, "kmeans_umap.pkl")
print("Saved.")
