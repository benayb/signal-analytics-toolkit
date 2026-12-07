"""Test whether a per-trial response differs significantly from baseline.

Two levels of test, matching two common repeated-measures designs:

- ``paired_response_test``: you already have one summary value per
  trial (e.g. a window mean) for baseline and response — run a
  paired (Wilcoxon signed-rank) test per unit across trials.
- ``trial_proportion_test``: you have raw baseline/response samples
  per trial — run a rank-sum test within each trial, then call a
  unit significant if enough of its trials individually cleared the
  threshold. Better suited when trial counts are small enough that a
  single paired test across trials is underpowered.

Both return a per-unit direction (did the response go up or down)
alongside significance, since "significant" alone doesn't say which
way.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def paired_response_test(
    baseline: np.ndarray, response: np.ndarray, alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired significance test of response vs. baseline, per unit, across trials.

    Parameters
    ----------
    baseline, response:
        Arrays of shape ``(n_units, n_trials)`` — one summary value
        per trial per unit (e.g. the mean of a baseline/response
        window).
    alpha:
        Significance threshold.

    Returns
    -------
    ``(p_values, direction, significant)``, each of shape
    ``(n_units,)``. ``direction`` is ``+1`` if the mean response >
    baseline, ``-1`` if less, ``0`` if undetermined (e.g. all-NaN).
    A unit with fewer than 1 valid trial, or with all-zero
    differences (Wilcoxon is undefined), gets ``p = NaN`` and
    ``significant = False``.
    """
    baseline = np.asarray(baseline, dtype=float)
    response = np.asarray(response, dtype=float)
    if baseline.shape != response.shape:
        raise ValueError("baseline and response must have the same shape")

    n_units = baseline.shape[0]
    p_values = np.full(n_units, np.nan)
    direction = np.zeros(n_units, dtype=int)

    for u in range(n_units):
        diff = response[u] - baseline[u]
        diff = diff[~np.isnan(diff)]
        if len(diff) < 1 or np.all(diff == 0):
            continue
        direction[u] = 1 if np.mean(diff) > 0 else -1
        try:
            _, p = stats.wilcoxon(diff)
            p_values[u] = p
        except ValueError:
            pass  # e.g. all-identical differences; leave p as NaN

    significant = p_values < alpha
    return p_values, direction, significant


def trial_proportion_test(
    baseline_trials: np.ndarray,
    response_trials: np.ndarray,
    alpha: float = 0.05,
    min_significant_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-trial rank-sum test, unit called significant by vote across trials.

    Parameters
    ----------
    baseline_trials, response_trials:
        Arrays of shape ``(n_units, n_trials, n_samples)`` — raw
        samples for the baseline/response period of each trial (the
        two periods may have a different number of samples from each
        other, but must match between baseline and response for a
        given call... actually no: each is compared only against its
        own counterpart per trial, so sample counts just need to
        match within each (unit, trial) pair between the two arrays'
        trial axis, not across trials).
    alpha:
        Per-trial significance threshold.
    min_significant_fraction:
        A unit is called significant overall if the fraction of its
        trials with ``p < alpha`` is at least this value.

    Returns
    -------
    ``(trial_p_values, significant_fraction, direction, significant)``.
    ``trial_p_values`` has shape ``(n_units, n_trials)``; the rest
    have shape ``(n_units,)``.
    """
    baseline_trials = np.asarray(baseline_trials, dtype=float)
    response_trials = np.asarray(response_trials, dtype=float)
    n_units, n_trials = baseline_trials.shape[:2]

    trial_p = np.full((n_units, n_trials), np.nan)
    for u in range(n_units):
        for t in range(n_trials):
            b = baseline_trials[u, t]
            r = response_trials[u, t]
            b = b[~np.isnan(b)]
            r = r[~np.isnan(r)]
            if len(b) == 0 or len(r) == 0:
                continue
            _, p = stats.ranksums(r, b)
            trial_p[u, t] = p

    significant_fraction = np.nanmean(trial_p < alpha, axis=1)
    significant = significant_fraction >= min_significant_fraction

    mean_diff = np.nanmean(response_trials, axis=2).mean(axis=1) - np.nanmean(
        baseline_trials, axis=2
    ).mean(axis=1)
    direction = np.sign(mean_diff).astype(int)

    return trial_p, significant_fraction, direction, significant
