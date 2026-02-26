# Week 8 Workshop

Dataset: `workshop_km.csv` contains social media comments.

## EDA


## Feature Extraction

### TF-IDF

- TF-IDF shape: (1048576, 50000)

### Variance Threshold at `0.0001`

- After variance threshold at `0.0001`: (1048576, 1509)

### `TruncatedSVD`

- `TruncatedSVD` is used because of its efficiency on sparse matrix as TF-IDF produces a sparse matrix.
    - Explained variance: `0.331`

### UMAP

- 20 dimensions

## Clustering

- `MiniBatchKMeans` and `AgglomerativeClustering` (Hierarchical) are used with just SVD features and SVBD + UMAP features.

- 10000 samples are used for the AgglomerativeClustering for manageable speed.

### Silhouette Scores

- kmeans_svd: 0.0494
- kmeans_umap: 0.1349
- agg_svd: 0.0150
- agg_umap: 0.1932

Clusters using UMAP features are significantly better than clusters using only SVD features. AgglomerativeClustering achieves higher score but it only uses a small subset of the dataset.