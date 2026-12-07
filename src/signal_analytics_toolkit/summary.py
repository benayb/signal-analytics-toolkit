"""Baseline z-scoring and trial-level summary statistics.

Complements ``windows.py``: once you have event-locked windows,
these functions reduce them to the numbers you'd actually plot or
test — a trial-averaged trace with SEM, or a single area-under-curve
value per trial for correlating against another measurement.
"""

from __future__ import annotations

import numpy as np

# numpy renamed trapz -> trapezoid in 2.0; support both.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def linear_detrend(signal: np.ndarray) -> np.ndarray:
    """Remove a linear trend from a 1D or 2D (channels x time) signal.

    Fits and subtracts a least-squares line per channel (per row, for
    2D input), skipping NaN samples in the fit. Useful ahead of
    z-scoring when a signal has slow drift that would otherwise bias
    the baseline mean/std.

    Parameters
    ----------
    signal:
        1D array of shape ``(n_time,)`` or 2D array of shape
        ``(n_channels, n_time)``.

    Returns
    -------
    Array the same shape as ``signal``, with the fitted linear trend
    subtracted per channel.
    """
    signal = np.asarray(signal, dtype=float)
    is_1d = signal.ndim == 1
    sig2d = signal[np.newaxis, :] if is_1d else signal

    x = np.arange(sig2d.shape[-1], dtype=float)
    detrended = np.empty_like(sig2d)
    for i in range(sig2d.shape[0]):
        row = sig2d[i]
        valid = ~np.isnan(row)
        if valid.sum() < 2:
            detrended[i] = row
            continue
        coeffs = np.polyfit(x[valid], row[valid], 1)
        detrended[i] = row - np.polyval(coeffs, x)

    return detrended[0] if is_1d else detrended


def zscore_baseline(
    signal: np.ndarray, baseline_start: int, baseline_end: int, detrend: bool = False
) -> np.ndarray:
    """Z-score a signal relative to a fixed baseline period.

    Parameters
    ----------
    signal:
        1D array of shape ``(n_time,)`` or 2D array of shape
        ``(n_channels, n_time)``.
    baseline_start, baseline_end:
        Index range (samples), applied along the time axis, used to
        compute the mean and standard deviation each channel is
        normalized against.
    detrend:
        If ``True``, apply ``linear_detrend`` to the whole signal
        before computing the baseline mean/std — useful when a signal
        has slow drift unrelated to the effect of interest.

    Returns
    -------
    Array the same shape as ``signal``: ``(signal - baseline_mean) /
    baseline_std``, computed per channel when 2D.
    """
    signal = np.asarray(signal, dtype=float)
    if detrend:
        signal = linear_detrend(signal)

    baseline = signal[..., baseline_start:baseline_end]

    mean = np.nanmean(baseline, axis=-1, keepdims=True)
    std = np.nanstd(baseline, axis=-1, keepdims=True)
    std = np.where(std == 0, np.nan, std)  # avoid divide-by-zero -> inf

    return (signal - mean) / std


def trial_average(windows: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error of the mean across trials.

    Parameters
    ----------
    windows:
        Array of event-locked windows, e.g. ``(n_events, window_len)``.
    axis:
        Which axis represents trials/events to average over. Defaults
        to 0 (the usual "events" axis from ``extract_event_windows``).

    Returns
    -------
    ``(mean, sem)``, each with ``axis`` removed from ``windows.shape``.
    """
    windows = np.asarray(windows, dtype=float)
    n = np.sum(~np.isnan(windows), axis=axis)
    mean = np.nanmean(windows, axis=axis)
    sem = np.nanstd(windows, axis=axis) / np.sqrt(np.maximum(n, 1))
    return mean, sem


def window_auc(windows: np.ndarray, dx: float = 1.0) -> np.ndarray:
    """Area under the curve (trapezoidal rule) for each window.

    Parameters
    ----------
    windows:
        Array with time as the last axis, e.g. ``(n_events,
        window_len)`` or ``(n_channels, n_events, window_len)``.
    dx:
        Sample spacing (e.g. ``1 / sampling_rate``) used to scale the
        integral into real time units. Defaults to 1 (integral in
        units of "samples").

    Returns
    -------
    Array with the last axis reduced away, one AUC value per window.
    """
    windows = np.asarray(windows, dtype=float)
    return _trapezoid(windows, dx=dx, axis=-1)
