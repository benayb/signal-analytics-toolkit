# signal-analytics-toolkit

Event-locked signal analysis for electrophysiology and multi-cell recordings. Process raw continuous traces, extract event-aligned windows, statistically test trial-by-trial responses, cluster response archetypes, and plot multi-cell population activity.

Built for neural and physiological time series, and applicable to any triggered sensor or telemetry data.

![Event-Locked Population Response Summary](assets/event_heatmap.png)

## What it does

| Module | Purpose |
|---|---|
| `processing` | Zero-phase Butterworth bandpass and IIR notch filters (`sosfiltfilt`/`filtfilt`) for removing slow baseline drift and narrowband line noise without phase lag, plus Savitzky-Golay smoothing, z-score normalization |
| `windows` | Extract fixed-length windows around a set of event indices from a 1D or multi-channel (channels x time) signal, with edge handling (drop or NaN-pad incomplete windows); baseline-correct each window against its own pre-event period |
| `summary` | linear-detrend, reduce a set of windows to trial-averaged mean ± SEM or per-trial area under curve |
| `significance` | Test whether a per-trial response differs significantly from baseline — either a paired test across trials on pre-summarized values, or a per-trial rank-sum test combined by a significant-trial-fraction vote |
| `clustering` | Compress trial-averaged response profiles with PCA and segment channels into functional archetypes via Silhouette-validated K-Means (`ClusterResult`) |
| `visualization` | Generate plots pairing sorted channel-by-time heatmaps with population `mean ± SEM` traces, and clustered signal average traces |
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

### 1. Live Web App (No Installation Required)
Explore the dashboard directly in your browser using the built-in synthetic multi-channel recording or uploading your own time-series CSV:  
👉 **[Launch Signal Analytics App](https://signal-analytics.streamlit.app/)** (Event-Locked Multi-Trace Signal Analyzer)

### 2. Run Locally
From the root of the repository, launch the Streamlit dashboard:

```bash
streamlit run src/streamlit/app.py
```

### 3. Python API

`signal_analytics_toolkit` works with any 2D continuous signal matrix of shape `(n_traces, n_time)`—whether rows represent sorted neural units, segmented imaging cells, LFP/EEG channels, or sensor streams.

```python
import numpy as np
import signal_analytics_toolkit as sa

# 1. Generate synthetic multi-trace recording (or load your own n_traces x n_time array)
rec = sa.simulate_multichannel_recording(
    n_channels=30,
    duration=150.0,
    fs=20.0,
    n_events=12,
    seed=0,
)

# 2. Condition continuous traces (filter, smooth, and full-trace z-score)
filtered = sa.bandpass_filter(rec.signal, lowcut=0.15, highcut=8.0, fs=rec.fs)
smoothed = sa.smooth_signal(filtered, window_length=7, polyorder=2)
normalized = sa.zscore_traces(smoothed, axis=-1)

# 3. Extract event-locked windows and subtract pre-event baseline
pre_samples = int(1.0 * rec.fs)   # 1.0 s pre-event
post_samples = int(4.0 * rec.fs)  # 4.0 s post-event

windows = sa.extract_event_windows(
    normalized,
    event_indices=rec.event_indices,
    pre_samples=pre_samples,
    post_samples=post_samples,
)
corrected = sa.baseline_correct_windows(windows, baseline_samples=pre_samples)
window_t = (np.arange(pre_samples + post_samples) - pre_samples) / rec.fs

# 4. Test per-trace modulation (pre-event baseline vs. post-event response)
baseline_means = corrected[:, :, :pre_samples].mean(axis=2)
response_means = corrected[:, :, pre_samples:].mean(axis=2)
p_vals, direction, significant = sa.paired_response_test(baseline_means, response_means)

# 5. Cluster responsive traces by temporal dynamics
mean_profiles, _ = sa.trial_average(corrected[significant], axis=1)
clusters = sa.cluster_response_profiles(mean_profiles, k_range=(2, 5))

# 6. Visualize peri-event heatmap and cluster response archetypes
sa.plot_event_heatmap(
    corrected,
    time=window_t,
    sort_window=(0.0, 4.0),
    entity_label="Cells",       # e.g., "Channels", "Units", "ROIs", "Sensors"
    signal_unit="z-score",      # e.g., "z-score", "ΔF/F", "µV", "Hz"
    save_path="event_heatmap.png",
    dark_mode=False
)

sa.plot_cluster_profiles(
    mean_profiles,
    labels=clusters.labels,
    time=window_t,
    signal_unit="z-score",
    save_path="cluster_profiles.png",
    dark_mode=False
)
```

## Project layout

```
signal-analytics-toolkit/
    ├── assets/
    │   ├── event_heatmap.png        # sorted response heatmap + population trace
    │   └── cluster_profiles.png     # functional response profiles clustered with unsupervised machine learning
    ├── src/signal_analytics_toolkit/
    │   ├── processing.py            # bandpass_filter, notch_filter, smooth_signal, zscore_traces
    │   ├── windows.py               # extract_event_windows, baseline_correct_windows
    │   ├── summary.py               # linear_detrend, trial_average, window_auc
    │   ├── significance.py          # paired_response_test, trial_proportion_test
    │   ├── clustering.py            # ClusterResult, cluster_response_profiles
    │   ├── visualization.py         # plot_event_heatmap, plot_cluster_profiles
    │   ├── matching.py              # match_nearest_unique
    │   ├── binning.py               # bin_average, group_average
    │   └── simulate.py              # SyntheticRecording, simulate_multichannel_recording
    ├── src/streamlit/
    │   ├── app.py                   # interactive Streamlit dashboard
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
