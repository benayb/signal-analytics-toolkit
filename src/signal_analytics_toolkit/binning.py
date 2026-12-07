"""Bin-and-average utilities for irregular or high-frequency data.

Two related operations: averaging values into fixed time bins (e.g.
downsampling a signal), and averaging values by an arbitrary group
label (e.g. a MATLAB-style ``accumarray``).
"""

from __future__ import annotations

import numpy as np


def bin_average(time: np.ndarray, values: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """Average ``values`` into fixed bins defined by ``bin_edges``, using ``time``.

    Parameters
    ----------
    time:
        1D array of timestamps (or any sortable coordinate) for each
        sample.
    values:
        1D array of values to average, same length as ``time``.
    bin_edges:
        1D array of ``n_bins + 1`` bin boundaries, e.g.
        ``np.arange(start, stop, bin_size)``.

    Returns
    -------
    Array of length ``len(bin_edges) - 1``: the mean of ``values``
    whose ``time`` falls in each bin, or NaN for an empty bin.
    """
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    bin_edges = np.asarray(bin_edges, dtype=float)
    n_bins = len(bin_edges) - 1

    bin_idx = np.digitize(time, bin_edges) - 1  # 0-indexed; out-of-range -> <0 or >=n_bins
    result = np.full(n_bins, np.nan)
    for b in range(n_bins):
        mask = bin_idx == b
        if np.any(mask):
            result[b] = np.nanmean(values[mask])
    return result


def group_average(group_ids: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average ``values`` grouped by an arbitrary label array.

    Parameters
    ----------
    group_ids:
        1D array of group labels (any hashable/sortable type — ints,
        strings, etc.), same length as ``values``.
    values:
        1D array of values to average within each group.

    Returns
    -------
    ``(unique_groups, group_means)``, sorted by group label.
    """
    group_ids = np.asarray(group_ids)
    values = np.asarray(values, dtype=float)

    unique_groups = np.unique(group_ids)
    group_means = np.array(
        [np.nanmean(values[group_ids == g]) for g in unique_groups]
    )
    return unique_groups, group_means
