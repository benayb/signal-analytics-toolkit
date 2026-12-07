"""Extract and baseline-correct fixed-length windows around event times.

The recurring pattern this generalizes: given a continuous signal and
a list of event onset indices, cut out a ``[onset - pre, onset + post]``
window around each one, then subtract that window's own pre-event
baseline so responses are comparable across trials regardless of
slow drift in the raw signal.
"""

from __future__ import annotations

import numpy as np


def extract_event_windows(
    signal: np.ndarray,
    event_indices: np.ndarray,
    pre_samples: int,
    post_samples: int,
    drop_incomplete: bool = True,
) -> np.ndarray:
    """Cut a window around each event index from a 1D or 2D signal.

    Parameters
    ----------
    signal:
        Either a 1D array of shape ``(n_time,)`` or a 2D array of
        shape ``(n_channels, n_time)``.
    event_indices:
        1D integer array of sample indices to center windows on.
    pre_samples, post_samples:
        Number of samples to include before and after each event
        index. Each window has length ``pre_samples + post_samples``.
    drop_incomplete:
        If ``True`` (default), events too close to either edge of the
        signal to fit a full window are silently skipped. If
        ``False``, such windows are padded with NaN instead.

    Returns
    -------
    - 1D input -> array of shape ``(n_events, window_len)``
    - 2D input -> array of shape ``(n_channels, n_events, window_len)``

    where ``n_events`` may be smaller than ``len(event_indices)`` when
    ``drop_incomplete=True``.
    """
    signal = np.asarray(signal, dtype=float)
    event_indices = np.asarray(event_indices, dtype=int)
    window_len = pre_samples + post_samples

    is_1d = signal.ndim == 1
    sig2d = signal[np.newaxis, :] if is_1d else signal
    n_channels, n_time = sig2d.shape

    starts = event_indices - pre_samples
    ends = event_indices + post_samples
    in_bounds = (starts >= 0) & (ends <= n_time)

    if drop_incomplete:
        usable = event_indices[in_bounds]
        windows = np.empty((n_channels, len(usable), window_len))
        for i, idx in enumerate(usable):
            windows[:, i, :] = sig2d[:, idx - pre_samples : idx + post_samples]
    else:
        windows = np.full((n_channels, len(event_indices), window_len), np.nan)
        for i, idx in enumerate(event_indices):
            s, e = idx - pre_samples, idx + post_samples
            clip_start = max(s, 0)
            clip_end = min(e, n_time)
            if clip_end <= clip_start:
                continue
            out_start = clip_start - s
            out_end = out_start + (clip_end - clip_start)
            windows[:, i, out_start:out_end] = sig2d[:, clip_start:clip_end]

    return windows[0] if is_1d else windows


def baseline_correct_windows(windows: np.ndarray, baseline_samples: int) -> np.ndarray:
    """Subtract each window's own pre-event baseline mean.

    Parameters
    ----------
    windows:
        Array with time as the last axis, e.g. the output of
        ``extract_event_windows`` — ``(n_events, window_len)`` or
        ``(n_channels, n_events, window_len)``.
    baseline_samples:
        Number of samples at the start of each window (i.e. the
        pre-event period) to average and subtract. Must be <=
        ``windows.shape[-1]``.

    Returns
    -------
    Array the same shape as ``windows``, baseline-subtracted along
    the last axis.
    """
    windows = np.asarray(windows, dtype=float)
    if baseline_samples > windows.shape[-1]:
        raise ValueError("baseline_samples cannot exceed the window length")

    baseline_mean = np.nanmean(windows[..., :baseline_samples], axis=-1, keepdims=True)
    return windows - baseline_mean
