import numpy as np

from signal_analytics_toolkit.processing import bandpass_filter, notch_filter, smooth_signal
import pytest

def test_bandpass_filter_isolates_target_band_and_zero_phase():
    fs = 200.0
    t = np.arange(0, 4.0, 1.0 / fs)
    # 0.2 Hz drift + 5 Hz signal + 60 Hz noise across 3 channels
    drift = 3.0 * np.sin(2 * np.pi * 0.2 * t)
    target = 1.5 * np.sin(2 * np.pi * 5.0 * t)
    hf_noise = 2.0 * np.sin(2 * np.pi * 60.0 * t)
    raw = np.vstack([drift + target + hf_noise for _ in range(3)])

    filtered = bandpass_filter(raw, lowcut=1.0, highcut=15.0, fs=fs, order=4)

    assert filtered.shape == raw.shape
    # Check middle region (away from filter edge transients) matches target with zero phase shift
    mid = slice(100, -100)
    corr = np.corrcoef(filtered[0, mid], target[mid])[0, 1]
    assert corr > 0.99
    assert np.allclose(filtered[0, mid], target[mid], atol=0.15)


def test_bandpass_filter_invalid_cutoffs_raise():
    x = np.zeros((2, 200))
    with pytest.raises(ValueError):
        bandpass_filter(x, lowcut=10.0, highcut=5.0, fs=100.0)
    with pytest.raises(ValueError):
        bandpass_filter(x, lowcut=1.0, highcut=60.0, fs=100.0)  # >= Nyquist


def test_notch_filter_attenuates_line_noise():
    fs = 200.0
    t = np.arange(0, 5.0, 1.0 / fs)
    clean = np.sin(2 * np.pi * 4.0 * t)
    hum = 2.5 * np.sin(2 * np.pi * 50.0 * t)
    noisy = clean + hum

    out = notch_filter(noisy, freq=50.0, fs=fs, quality_factor=30.0)
    assert out.shape == noisy.shape
    mid = slice(150, -150)
    assert np.std(out[mid] - clean[mid]) < 0.1


def test_notch_filter_invalid_freq_raises():
    with pytest.raises(ValueError):
        notch_filter(np.zeros(100), freq=50.0, fs=100.0)  # == Nyquist


def test_smooth_signal_reduces_noise_and_validates_window():
    rng = np.random.default_rng(7)
    t = np.linspace(0, 2 * np.pi, 200)
    clean = np.sin(t)
    noisy = clean + rng.normal(0, 0.25, size=(4, 200))

    smoothed = smooth_signal(noisy, window_length=15, polyorder=3)
    assert smoothed.shape == noisy.shape
    assert np.mean((smoothed - clean) ** 2) < np.mean((noisy - clean) ** 2)

    with pytest.raises(ValueError):
        smooth_signal(noisy, window_length=10, polyorder=3)  # even window_length
    with pytest.raises(ValueError):
        smooth_signal(noisy, window_length=3, polyorder=3)   # window_length <= polyorder