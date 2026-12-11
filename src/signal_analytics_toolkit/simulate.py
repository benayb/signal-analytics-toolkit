from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SyntheticRecording:
    """Container for a simulated multi-channel event-locked recording."""

    signal: np.ndarray
    time: np.ndarray
    fs: float
    event_indices: np.ndarray
    event_times: np.ndarray
    labels: np.ndarray


def simulate_multichannel_recording(
    n_channels: int = 30,
    duration: float = 150.0,
    fs: float = 20.0,
    n_events: int = 12,
    drift_freq: float = 0.05,
    drift_amp: float = 1.2,
    noise_std: float = 0.35,
    line_noise_freq: float | None = None,
    line_noise_amp: float = 0.0,
    seed: int = 0,
) -> SyntheticRecording:
    """Simulate a continuous multi-channel recording with repeated event responses.

    Generates three balanced channel archetypes across ``n_channels``:
      - Group 0 (first third):  Transient onset burst (fast rise, exponential decay)
      - Group 1 (second third): Sustained step excitation
      - Group 2 (final third):  Post-event suppression (inhibited response)

    Parameters
    ----------
    n_channels : int, default=30
        Number of recording channels.
    duration : float, default=150.0
        Total recording length in seconds.
    fs : float, default=20.0
        Sampling rate in Hz.
    n_events : int, default=12
        Number of non-overlapping trigger events to inject.
    drift_freq : float, default=0.05
        Frequency (Hz) of slow sinusoidal baseline drift.
    drift_amp : float, default=1.2
        Amplitude of slow baseline drift.
    noise_std : float, default=0.35
        Standard deviation of additive Gaussian background noise.
    line_noise_freq : float or None, default=None
        Optional narrowband interference frequency in Hz (e.g., 50.0 or 60.0).
    line_noise_amp : float, default=0.0
        Amplitude of narrowband interference when ``line_noise_freq`` is set.
    seed : int, default=0
        Random seed for reproducibility.

    Returns
    -------
    SyntheticRecording
        Dataclass containing ``signal`` of shape ``(n_channels, n_time)``,
        ``time`` axis, ``fs``, ``event_indices``, ``event_times``, and
        ground-truth archetype ``labels`` (0, 1, or 2).
    """
    rng = np.random.default_rng(seed)
    n_time = int(round(duration * fs))
    time = np.arange(n_time) / fs

    # Background noise + slow low-frequency drift
    phases = rng.uniform(0, 2 * np.pi, size=(n_channels, 1))
    drift = drift_amp * np.sin(2 * np.pi * drift_freq * time + phases)
    signal = drift + rng.normal(0.0, noise_std, size=(n_channels, n_time))

    if line_noise_freq is not None and line_noise_amp > 0:
        signal += line_noise_amp * np.sin(2 * np.pi * line_noise_freq * time)

    # Choose well-spaced event indices away from recording boundaries
    margin = int(round(5.0 * fs))
    min_spacing = int(round(6.0 * fs))
    candidates = np.arange(margin, n_time - margin)
    if len(candidates) < n_events * min_spacing:
        event_indices = np.sort(rng.choice(candidates, size=n_events, replace=False))
    else:
        chosen: list[int] = []
        pool = candidates.copy()
        while len(chosen) < n_events and len(pool) > 0:
            idx = int(rng.choice(pool))
            chosen.append(idx)
            pool = pool[np.abs(pool - idx) >= min_spacing]
        event_indices = np.sort(np.array(chosen, dtype=int))

    # Build 4-second post-event response kernels
    resp_len = int(round(4.0 * fs))
    time_post = np.linspace(0.0, 4.0, resp_len)
    kernel_transient = np.exp(-time_post / 0.7) * 2.5
    kernel_sustained = np.ones_like(time_post) * 1.4
    kernel_inhibited = -np.exp(-time_post / 1.5) * 1.6

    # Assign channels to 3 ground-truth response archetypes
    splits = np.array_split(np.arange(n_channels), 3)
    labels = np.zeros(n_channels, dtype=int)
    labels[splits[1]] = 1
    labels[splits[2]] = 2

    for idx in event_indices:
        end_idx = min(idx + resp_len, n_time)
        seg_len = end_idx - idx
        for ch in range(n_channels):
            amp = rng.uniform(0.7, 1.3)
            if labels[ch] == 0:
                signal[ch, idx:end_idx] += amp * kernel_transient[:seg_len]
            elif labels[ch] == 1:
                signal[ch, idx:end_idx] += amp * kernel_sustained[:seg_len]
            else:
                signal[ch, idx:end_idx] += amp * kernel_inhibited[:seg_len]

    return SyntheticRecording(
        signal=signal,
        time=time,
        fs=fs,
        event_indices=event_indices,
        event_times=time[event_indices],
        labels=labels,
    )
