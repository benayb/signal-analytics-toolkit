import numpy as np

from signal_analytics_toolkit import bin_average, group_average


def test_bin_average_basic():
    time = np.array([0.1, 0.4, 0.6, 1.1, 1.9])
    values = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    bin_edges = np.array([0.0, 1.0, 2.0])

    result = bin_average(time, values, bin_edges)

    assert result.shape == (2,)
    assert result[0] == np.mean([10.0, 20.0, 30.0])
    assert result[1] == np.mean([40.0, 50.0])


def test_bin_average_empty_bin_is_nan():
    time = np.array([0.1, 0.2])
    values = np.array([1.0, 2.0])
    bin_edges = np.array([0.0, 1.0, 2.0, 3.0])  # bins 1 and 2 are empty

    result = bin_average(time, values, bin_edges)
    assert result[0] == 1.5
    assert np.isnan(result[1])
    assert np.isnan(result[2])


def test_group_average_basic():
    group_ids = np.array(["a", "b", "a", "c", "b"])
    values = np.array([1.0, 10.0, 3.0, 100.0, 20.0])

    groups, means = group_average(group_ids, values)

    assert list(groups) == ["a", "b", "c"]
    assert np.allclose(means, [2.0, 15.0, 100.0])


def test_group_average_numeric_ids():
    group_ids = np.array([1, 1, 2, 2, 2])
    values = np.array([1.0, 3.0, 4.0, 4.0, 4.0])

    groups, means = group_average(group_ids, values)
    assert list(groups) == [1, 2]
    assert np.allclose(means, [2.0, 4.0])
