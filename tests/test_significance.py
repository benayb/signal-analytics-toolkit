import numpy as np
import pytest

from signal_analytics_toolkit import paired_response_test, trial_proportion_test


def test_paired_response_test_detects_clear_increase():
    rng = np.random.default_rng(0)
    n_trials = 20
    baseline = rng.normal(0, 0.5, size=(2, n_trials))
    response = baseline.copy()
    response[0] += 3.0  # unit 0: clear, consistent increase
    # unit 1: no real effect, same distribution as baseline
    response[1] = rng.normal(0, 0.5, size=n_trials)

    p_values, direction, significant = paired_response_test(baseline, response, alpha=0.05)

    assert direction[0] == 1
    assert significant[0]
    assert not significant[1]


def test_paired_response_test_detects_decrease():
    baseline = np.tile(np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0]), (1, 1))
    response = baseline - np.array([1.0, 1.2, 0.9, 1.1, 1.0, 1.3])

    p_values, direction, significant = paired_response_test(baseline, response, alpha=0.05)
    assert direction[0] == -1


def test_paired_response_test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        paired_response_test(np.zeros((2, 3)), np.zeros((2, 4)))


def test_paired_response_test_handles_all_nan_unit():
    baseline = np.array([[np.nan, np.nan, np.nan]])
    response = np.array([[np.nan, np.nan, np.nan]])
    p_values, direction, significant = paired_response_test(baseline, response)
    assert np.isnan(p_values[0])
    assert not significant[0]


def test_trial_proportion_test_detects_consistent_effect():
    rng = np.random.default_rng(1)
    n_trials, n_samples = 10, 30
    # unit 0: response consistently higher than baseline in every trial
    baseline = rng.normal(0, 1, size=(1, n_trials, n_samples))
    response = baseline + 5.0
    trial_p, frac_sig, direction, significant = trial_proportion_test(
        baseline, response, alpha=0.05, min_significant_fraction=0.5
    )

    assert frac_sig[0] > 0.5
    assert significant[0]
    assert direction[0] == 1


def test_trial_proportion_test_no_effect_not_significant():
    rng = np.random.default_rng(2)
    n_trials, n_samples = 10, 30
    baseline = rng.normal(0, 1, size=(1, n_trials, n_samples))
    response = rng.normal(0, 1, size=(1, n_trials, n_samples))  # same distribution

    _, frac_sig, _, significant = trial_proportion_test(baseline, response, alpha=0.05)
    assert not significant[0]
