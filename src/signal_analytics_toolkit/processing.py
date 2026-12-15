from __future__ import annotations

import numpy as np
from scipy import signal


def bandpass_filter(
    data: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter along the specified axis.

    Parameters
    ----------
    data : np.ndarray
        Input signal array, e.g. ``(n_time,)`` or ``(n_channels, n_time)``.
    lowcut : float
        Low cutoff frequency in Hz.
    highcut : float
        High cutoff frequency in Hz.
    fs : float
        Sampling frequency in Hz.
    order : int, default=4
        Butterworth filter order.
    axis : int, default=-1
        Axis along which to filter.

    Returns
    -------
    np.ndarray
        Filtered array with the same shape as ``data``.
    """
    arr = np.asarray(data, dtype=float)
    nyq = 0.5 * fs
    if not (0 < lowcut < highcut < nyq):
        raise ValueError(
            f"Require 0 < lowcut ({lowcut}) < highcut ({highcut}) < Nyquist ({nyq})."
        )
    sos = signal.butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
    return signal.sosfiltfilt(sos, arr, axis=axis)


def notch_filter(
    data: np.ndarray,
    freq: float,
    fs: float,
    quality_factor: float = 30.0,
    axis: int = -1,
) -> np.ndarray:
    """Remove narrowband periodic interference (e.g., 50/60 Hz line noise) via zero-phase IIR notch."""
    arr = np.asarray(data, dtype=float)
    nyq = 0.5 * fs
    if not (0 < freq < nyq):
        raise ValueError(f"Notch frequency ({freq}) must be between 0 and Nyquist ({nyq}).")
    b, a = signal.iirnotch(freq / nyq, quality_factor)
    return signal.filtfilt(b, a, arr, axis=axis)


def smooth_signal(
    data: np.ndarray,
    window_length: int = 11,
    polyorder: int = 3,
    axis: int = -1,
) -> np.ndarray:
    """Smooth signal traces using a Savitzky-Golay filter while preserving peak morphology."""
    arr = np.asarray(data, dtype=float)
    if window_length % 2 == 0 or window_length <= polyorder:
        raise ValueError("window_length must be odd and strictly greater than polyorder.")
    return signal.savgol_filter(arr, window_length=window_length, polyorder=polyorder, axis=axis)

def zscore_traces(
    signal: np.ndarray,
    axis: int = -1,
    eps: float = 1e-8,
) -> np.ndarray:
    """Standardize continuous traces along time to zero mean and unit variance."""
    arr = np.asarray(signal, dtype=float)
    mean = np.nanmean(arr, axis=axis, keepdims=True)
    std = np.nanstd(arr, axis=axis, keepdims=True)
    return (arr - mean) / np.maximum(std, eps)