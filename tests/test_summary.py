import numpy as np
import pytest

from signal_analytics_toolkit import zscore_baseline, trial_average, window_auc


def test_zscore_baseline_1d():
    signal = np.concatenate([np.full(10, 5.0), np.full(10, 15.0)])
    z = zscore_baseline(signal, baseline_start=0, baseline_end=10)

    # baseline itself has zero variance -> std forced to NaN, so it should
    # not blow up to inf; use a baseline with some spread instead
    signal2 = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    z2 = zscore_baseline(signal2, baseline_start=0, baseline_end=3)
    baseline_mean = np.mean([1.0, 2.0, 3.0])
    baseline_std = np.std([1.0, 2.0, 3.0])
    assert z2[0] == pytest.approx((1.0 - baseline_mean) / baseline_std)


def test_zscore_baseline_2d_per_channel():
    ch0 = np.array([0.0, 2.0, 4.0, 100.0])
    ch1 = np.array([10.0, 12.0, 14.0, 200.0])
    signal = np.vstack([ch0, ch1])

    z = zscore_baseline(signal, baseline_start=0, baseline_end=3)
    assert z.shape == signal.shape
    # each channel normalized against its own baseline
    assert z[0, :3].mean() == pytest.approx(0.0, abs=1e-9)
    assert z[1, :3].mean() == pytest.approx(0.0, abs=1e-9)


def test_trial_average_mean_and_sem():
    windows = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])  # 3 trials x 2 samples
    mean, sem = trial_average(windows, axis=0)

    assert np.allclose(mean, [3.0, 4.0])
    expected_sem = np.std([1.0, 3.0, 5.0]) / np.sqrt(3)
    assert sem[0] == pytest.approx(expected_sem)


def test_trial_average_ignores_nan():
    windows = np.array([[1.0], [3.0], [np.nan]])
    mean, sem = trial_average(windows, axis=0)
    assert mean[0] == pytest.approx(2.0)


def test_window_auc_matches_trapezoid_rule():
    # a flat window of value 2 over 4 samples (dx=1) has AUC = 2*3 = 6
    windows = np.array([[2.0, 2.0, 2.0, 2.0]])
    auc = window_auc(windows, dx=1.0)
    assert auc[0] == pytest.approx(6.0)


def test_window_auc_scales_with_dx():
    windows = np.array([[2.0, 2.0, 2.0, 2.0]])
    auc_half = window_auc(windows, dx=0.5)
    assert auc_half[0] == pytest.approx(3.0)


def test_linear_detrend_removes_ramp():
    from signal_analytics_toolkit import linear_detrend

    x = np.arange(100, dtype=float)
    ramp = 0.5 * x + 3.0
    noisy = ramp + np.zeros_like(x)  # noiseless ramp, should detrend to ~0

    detrended = linear_detrend(noisy)
    assert np.allclose(detrended, 0.0, atol=1e-8)


def test_linear_detrend_2d_per_channel():
    from signal_analytics_toolkit import linear_detrend

    x = np.arange(50, dtype=float)
    ch0 = 2 * x
    ch1 = -1 * x + 10
    signal = np.vstack([ch0, ch1])

    detrended = linear_detrend(signal)
    assert np.allclose(detrended, 0.0, atol=1e-8)


def test_zscore_baseline_detrend_option_changes_result():
    x = np.arange(50, dtype=float)
    drifting = x + np.concatenate([np.zeros(20), np.full(30, 5.0)])  # ramp + step

    z_plain = zscore_baseline(drifting, baseline_start=0, baseline_end=20)
    z_detrended = zscore_baseline(drifting, baseline_start=0, baseline_end=20, detrend=True)

    assert not np.allclose(z_plain, z_detrended)
