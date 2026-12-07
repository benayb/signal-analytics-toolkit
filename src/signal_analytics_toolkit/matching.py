"""One-to-one nearest-value matching between two arrays.

Useful for reconciling two sets of timestamped or valued records
where each element of the target set may only be matched once — e.g.
lining up events from two independently-logged sources by nearest
timestamp, without letting one target event get claimed by multiple
source events.
"""

from __future__ import annotations

import numpy as np


def match_nearest_unique(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Match each element of ``target`` to its nearest still-unused value in ``source``.

    Parameters
    ----------
    source:
        1D array of candidate values to match against. Each value can
        be used at most once.
    target:
        1D array of values to find a match for.

    Returns
    -------
    Array of shape ``(len(target), 2)``: column 0 is the matched
    ``source`` value (or NaN if no unused source value remained),
    column 1 is the corresponding ``target`` value, in the same order
    as ``target``.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)

    order = np.argsort(source)
    sorted_source = source[order]
    used = np.zeros(len(source), dtype=bool)

    result = np.full((len(target), 2), np.nan)
    result[:, 1] = target

    for i, value in enumerate(target):
        idx = np.searchsorted(sorted_source, value)
        left, right = idx - 1, idx
        candidates = [
            c for c in (left, right) if 0 <= c < len(sorted_source) and not used[order[c]]
        ]

        # widen outward if the immediate neighbors are already used
        while not candidates and (left > 0 or right < len(sorted_source) - 1):
            left -= 1
            right += 1
            candidates = [
                c
                for c in (left, right)
                if 0 <= c < len(sorted_source) and not used[order[c]]
            ]

        if not candidates:
            continue

        best = min(candidates, key=lambda c: abs(sorted_source[c] - value))
        used[order[best]] = True
        result[i, 0] = sorted_source[best]

    return result
