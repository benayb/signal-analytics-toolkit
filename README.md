# signal-analytics-toolkit

Building blocks for event-locked time-series analysis: condition raw continuous signals, extract event-aligned windows, baseline-correct and statistically test per-trial responses, segment functional response archetypes via unsupervised clustering, and generate diagnostic population visualizations.

Applies to any repeated-trial signal-analysis setting: sensor readings around a trigger, a physiological trace around a stimulus, a log metric around a deploy — anything reducible to "(signal, event times) in, per-trial response & archetypes out."

![Event-Locked Population Response Summary](assets/population_summary.png)

## What it does

| Module | Purpose |
|---|---|
| `filtering` | Zero-phase Butterworth bandpass and IIR notch filters (`sosfiltfilt`/`filtfilt`) for removing slow baseline drift and narrowband line noise without phase lag, plus Savitzky-Golay smoothing |
| `windows` | Extract fixed-length windows around a set of event indices from a 1D or multi-channel (channels x time) signal, with edge handling (drop or NaN-pad incomplete windows); baseline-correct each window against its own pre-event period |
| `summary` | Z-score a signal against a baseline period (with an optional linear-detrend step first); reduce a set of windows to trial-averaged mean ± SEM or per-trial area under curve |
| `significance` | Test whether a per-trial response differs significantly from baseline — either a paired test across trials on pre-summarized values, or a per-trial rank-sum test combined by a significant-trial-fraction vote |
| `clustering` | Compress trial-averaged response profiles with PCA and segment channels into functional archetypes via Silhouette-validated K-Means (`ClusterResult`) |
| `visualization` | Generate publication-grade diagnostic plots pairing sorted channel-by-time heatmaps with population `mean ± SEM` traces, plus small-multiples cluster archetype trajectories |
| `matching` | One-to-one nearest-value matching between two arrays, where each target value can claim at most one source value |
| `binning` | Average values into fixed time bins, or by an arbitrary group label (a generic grouped-average / "accumarray"-style utility) |
| `simulate` | Generate reproducible synthetic multi-channel recordings with configurable baseline drift, narrowband interference, Gaussian noise, and distinct ground-truth response archetypes |

## Install

```bash
git clone [https://github.com/benayb/signal-analytics-toolkit.git](https://github.com/benayb/signal-analytics-toolkit.git)
cd signal-analytics-toolkit
python -m pip install -e ".[dev]"
```

## Usage

import numpy as np
from signal_analytics_toolkit import (
    simulate_multichannel_recording,
    bandpass_filter, notch_filter, smooth_signal,
    extract_event_windows, baseline_correct_windows,
    zscore_baseline, linear_detrend, trial_average, window_auc,
    paired_response_test, trial_proportion_test,
    cluster_response_profiles,
    plot_event_heatmap, plot_cluster_profiles,
    match_nearest_unique,
    bin_average, group_average,
)

# --- 1. simulate or load multi-channel telemetry: (n_channels, n_time) ---
rec = simulate_multichannel_recording(n_channels=30, duration=150.0, fs=20.0, n_events=12, seed=0)

# --- 2. zero-phase signal conditioning ---
cleaned = bandpass_filter(rec.signal, lowcut=0.15, highcut=8.0, fs=rec.fs)
cleaned = smooth_signal(cleaned, window_length=7, polyorder=2)

# --- 3. windowing + baseline correction -> (n_channels, n_trials, n_time) ---
pre, post = int(1 * rec.fs), int(4 * rec.fs)
windows = extract_event_windows(cleaned, rec.event_indices, pre_samples=pre, post_samples=post)
corrected = baseline_correct_windows(windows, baseline_samples=pre)
window_t = (np.arange(pre + post) - pre) / rec.fs

# --- 4. trial-averaged response & per-trial AUC ---
mean, sem = trial_average(corrected, axis=1)
auc = window_auc(corrected[:, :, pre:], dx=1 / rec.fs)

# --- 5. statistical significance testing ---
baseline_means = corrected[:, :, :pre].mean(axis=2)   # (n_channels, n_trials)
response_means = corrected[:, :, pre:].mean(axis=2)
p_values, direction, significant = paired_response_test(baseline_means, response_means)

# --- 6. unsupervised response cluster & plots ---
sig_profiles, _ = trial_average(corrected[significant], axis=1)
clusters = cluster_response_profiles(sig_profiles, k_range=(2, 5), n_components=0.90)

plot_event_heatmap(corrected, time=window_t, sort_window=(0.0, 4.0), save_path="assets/population_summary.png")
plot_cluster_profiles(sig_profiles, labels=clusters.labels, time=window_t, save_path="assets/cluster_archetypes.png")

# --- standalone utilities ---
z = zscore_baseline(rec.signal, baseline_start=0, baseline_end=200, detrend=True)
matched = match_nearest_unique(source_timestamps, target_timestamps)
binned = bin_average(time, values, bin_edges=np.arange(0, 60, 1.0))

See [`notebooks/workflow.ipynb`](notebooks/workflow.ipynb) for a runnable demo of the pipeline on a synthetic multi-channel recording.

## Project layout

```
signal-analytics-toolkit/
├── assets/
│   ├── population_summary.png   # sorted response heatmap + population trace
│   └── cluster_archetypes.png   # discovered functional response profiles
├── src/signal_analytics_toolkit/
│   ├── filtering.py             # bandpass_filter, notch_filter, smooth_signal
│   ├── windows.py               # extract_event_windows, baseline_correct_windows
│   ├── summary.py               # zscore_baseline, linear_detrend, trial_average, window_auc
│   ├── significance.py          # paired_response_test, trial_proportion_test
│   ├── clustering.py            # ClusterResult, cluster_response_profiles
│   ├── visualization.py         # plot_event_heatmap, plot_cluster_profiles
│   ├── matching.py              # match_nearest_unique
│   ├── binning.py               # bin_average, group_average
│   └── simulate.py              # SyntheticRecording, simulate_multichannel_recording
├── tests/                       # pytest, synthetic signals only
├── notebooks/                   # runnable example workflow
├── pyproject.toml
└── requirements.txt
```

## Testing

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
