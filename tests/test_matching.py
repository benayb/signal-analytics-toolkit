import numpy as np

from signal_analytics_toolkit import match_nearest_unique


def test_match_nearest_unique_basic():
    source = np.array([1.0, 2.0, 3.0, 100.0])
    target = np.array([1.1, 2.1, 2.2, 50.0])

    result = match_nearest_unique(source, target)

    assert np.allclose(result[:, 0], [1.0, 2.0, 3.0, 100.0])
    assert np.allclose(result[:, 1], target)


def test_match_nearest_unique_no_double_assignment():
    source = np.array([5.0, 5.1])
    target = np.array([5.0, 5.05, 5.2])

    result = match_nearest_unique(source, target)
    matched = result[~np.isnan(result[:, 0]), 0]
    # each source value used at most once
    assert len(matched) == len(np.unique(matched))


def test_match_nearest_unique_handles_exhaustion():
    source = np.array([1.0, 2.0])
    target = np.array([1.0, 2.0, 3.0])

    result = match_nearest_unique(source, target)
    assert np.isnan(result[2, 0])  # third target has no source left
    assert result[2, 1] == 3.0


def test_match_nearest_unique_empty_source():
    result = match_nearest_unique(np.array([]), np.array([1.0, 2.0]))
    assert np.all(np.isnan(result[:, 0]))
