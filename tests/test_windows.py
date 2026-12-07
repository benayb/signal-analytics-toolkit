import numpy as np
import pytest

from signal_analytics_toolkit import extract_event_windows, baseline_correct_windows


def test_extract_windows_1d_basic():
    sig = np.arange(100, dtype=float)
    events = np.array([20, 50])
    windows = extract_event_windows(sig, events, pre_samples=5, post_samples=10)

    assert windows.shape == (2, 15)
    assert np.array_equal(windows[0], np.arange(15, 30))
    assert np.array_equal(windows[1], np.arange(45, 60))


def test_extract_windows_drops_incomplete_by_default():
    sig = np.arange(100, dtype=float)
    # last event too close to the end for post_samples=10
    events = np.array([20, 95])
    windows = extract_event_windows(sig, events, pre_samples=5, post_samples=10)
    assert windows.shape == (1, 15)


def test_extract_windows_pads_when_not_dropping():
    sig = np.arange(100, dtype=float)
    events = np.array([95])
    windows = extract_event_windows(
        sig, events, pre_samples=5, post_samples=10, drop_incomplete=False
    )
    assert windows.shape == (1, 15)
    assert np.array_equal(windows[0, :10], np.arange(90, 100))
    assert np.all(np.isnan(windows[0, 10:]))


def test_extract_windows_2d_channels():
    sig = np.vstack([np.arange(50, dtype=float), np.arange(50, dtype=float) * 2])
    events = np.array([25])
    windows = extract_event_windows(sig, events, pre_samples=5, post_samples=5)

    assert windows.shape == (2, 1, 10)
    assert np.array_equal(windows[0, 0], np.arange(20, 30))
    assert np.array_equal(windows[1, 0], np.arange(20, 30) * 2)


def test_baseline_correct_windows_zeroes_baseline_mean():
    windows = np.array([[10.0, 12.0, 14.0, 100.0, 200.0]])
    corrected = baseline_correct_windows(windows, baseline_samples=3)
    assert corrected[0, :3].mean() == pytest.approx(0.0)
    # the shift applied should equal the original baseline mean (12.0)
    assert corrected[0, 3] == pytest.approx(100.0 - 12.0)


def test_baseline_correct_windows_rejects_oversized_baseline():
    windows = np.zeros((1, 5))
    with pytest.raises(ValueError):
        baseline_correct_windows(windows, baseline_samples=10)
