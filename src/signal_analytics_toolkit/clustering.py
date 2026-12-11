from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusterResult:
    labels: np.ndarray
    n_clusters: int
    silhouette: float
    embeddings: np.ndarray
    explained_variance_ratio: np.ndarray
    centroids_time_domain: np.ndarray


def cluster_response_profiles(
    profiles: np.ndarray,
    k_range: tuple[int, int] = (2, 6),
    n_components: int | float = 0.90,
    standardize_features: bool = False,
    random_state: int = 42,
) -> ClusterResult:
    """Segment channel response profiles into functional archetypes via PCA + K-Means.

    Automatically evaluates ``k`` across ``k_range`` and selects the partition
    maximizing mean Silhouette score.

    Parameters
    ----------
    profiles : np.ndarray
        2D array of shape ``(n_channels, n_time)`` (e.g. trial-averaged Z-scored responses).
    k_range : tuple[int, int], default=(2, 6)
        Inclusive ``(min_k, max_k)`` range of cluster counts to evaluate.
    n_components : int or float, default=0.90
        Number of PCA components or fraction of variance to retain.
    standardize_features : bool, default=False
        Whether to Z-score each time bin across channels before PCA. Set False if
        amplitude differences across channels carry meaningful signal.
    random_state : int, default=42
        Seed for reproducible clustering.

    Returns
    -------
    ClusterResult
        Dataclass containing cluster labels, optimal ``k``, Silhouette score,
        PCA embeddings, variance ratios, and time-domain cluster centroids.
    """
    X = np.asarray(profiles, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array (n_channels, n_time), got shape {X.shape}.")

    # Drop any channels containing NaNs before clustering, mapping back afterwards
    valid_mask = ~np.isnan(X).any(axis=1)
    X_valid = X[valid_mask]
    n_valid = X_valid.shape[0]

    min_k, max_k = k_range
    max_k = min(max_k, n_valid - 1)
    if n_valid < 3 or max_k < min_k:
        raise ValueError("Not enough valid non-NaN channels to perform Silhouette-validated clustering.")

    if standardize_features:
        X_proc = StandardScaler().fit_transform(X_valid)
    else:
        X_proc = X_valid

    pca = PCA(n_components=n_components, random_state=random_state)
    embeddings_valid = pca.fit_transform(X_proc)

    best_score = -1.0
    best_labels = None
    best_k = min_k

    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        preds = km.fit_predict(embeddings_valid)
        score = float(silhouette_score(embeddings_valid, preds))
        if score > best_score:
            best_score = score
            best_labels = preds
            best_k = k

    # Reconstruct full arrays (assigning -1 / NaN to invalid channels)
    full_labels = np.full(X.shape[0], -1, dtype=int)
    full_labels[valid_mask] = best_labels

    full_embeddings = np.full((X.shape[0], embeddings_valid.shape[1]), np.nan)
    full_embeddings[valid_mask] = embeddings_valid

    centroids = np.vstack([
        np.nanmean(X_valid[best_labels == c], axis=0) for c in range(best_k)
    ])

    return ClusterResult(
        labels=full_labels,
        n_clusters=best_k,
        silhouette=best_score,
        embeddings=full_embeddings,
        explained_variance_ratio=pca.explained_variance_ratio_,
        centroids_time_domain=centroids,
    )