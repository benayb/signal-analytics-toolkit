import numpy as np
from sklearn.metrics import adjusted_rand_score
from signal_analytics_toolkit.clustering import cluster_response_profiles, ClusterResult
import pytest


def test_cluster_response_profiles_recovers_archetypes_and_handles_nans():
    rng = np.random.default_rng(42)
    t = np.linspace(-1, 4, 100)
    post = t >= 0

    # Construct 3 well-separated temporal archetypes (10 channels each)
    g0 = np.tile(np.exp(-np.maximum(0, t) / 0.5) * post * 3.0, (10, 1))
    g1 = np.tile(post.astype(float) * 2.0, (10, 1))
    g2 = np.tile(-post.astype(float) * 2.0, (10, 1))
    profiles = np.vstack([g0, g1, g2]) + rng.normal(0, 0.15, size=(30, 100))
    true_labels = np.array([0] * 10 + [1] * 10 + [2] * 10)

    # Inject a NaN row to verify NaN-safe masking and index mapping
    profiles[5, 10] = np.nan

    res = cluster_response_profiles(
        profiles, k_range=(2, 5), n_components=0.90, standardize_features=False, random_state=42
    )

    assert isinstance(res, ClusterResult)
    assert res.n_clusters == 3
    assert res.silhouette > 0.6
    assert res.labels.shape == (30,)
    assert res.labels[5] == -1
    assert np.isnan(res.embeddings[5]).all()
    assert res.centroids_time_domain.shape == (3, 100)

    valid = res.labels >= 0
    assert adjusted_rand_score(true_labels[valid], res.labels[valid]) == pytest.approx(1.0)


def test_cluster_response_profiles_validation_errors():
    with pytest.raises(ValueError):
        cluster_response_profiles(np.zeros((5, 4, 10)))  # 3D instead of 2D
    with pytest.raises(ValueError):
        cluster_response_profiles(np.zeros((2, 20)), k_range=(2, 4))  # too few channels