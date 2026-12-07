# signal-analytics-toolkit

 Building blocks for event-locked time-series analysis: given one or more continuous signals and a list of event times, extract a window around each event, correct it against a pre-event baseline, test whether the response is significant, and summarize the result across trials.

Applies to any repeated-trial signal-analysis setting: sensor readings around a trigger, a market series around an announcement, a physiological trace around a stimulus, a log metric around a deploy — anything reducible to "(signal, event times) in, per-trial response out."

## What it does

| Module | Purpose |
|---|---|
| `windows` | Extract fixed-length windows around a set of event indices from a 1D or multi-channel (channels x time) signal, with edge handling (drop or NaN-pad incomplete windows); baseline-correct each window against its own pre-event period |
| `summary` | Z-score a signal against a baseline period (with an optional linear-detrend step first); reduce a set of windows to trial-averaged mean ± SEM or per-trial area under curve |
| `significance` | Test whether a per-trial response differs significantly from baseline — either a paired test across trials on pre-summarized values, or a per-trial rank-sum test combined by a significant-trial-fraction vote |
| `matching` | One-to-one nearest-value matching between two arrays, where each target value can claim at most one source value |
| `binning` | Average values into fixed time bins, or by an arbitrary group label (a generic grouped-average / "accumarray"-style utility) |

## Install

```bash
git clone https://github.com/benayb/signal-analytics-toolkit.git
cd signal-analytics-toolkit
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
from signal_analytics_toolkit import (
    extract_event_windows, baseline_correct_windows,
    zscore_baseline, linear_detrend, trial_average, window_auc,
    paired_response_test, trial_proportion_test,
    match_nearest_unique,
    bin_average, group_average,
)

# --- windowing + baseline correction ---
# signal: (n_channels, n_time), e.g. multiple sensor channels over one long recording
windows = extract_event_windows(signal, event_indices, pre_samples=20, post_samples=100)
corrected = baseline_correct_windows(windows, baseline_samples=20)

# --- trial-averaged response, per-trial AUC ---
mean, sem = trial_average(corrected, axis=1)
auc = window_auc(corrected[:, :, 20:], dx=1 / sampling_rate)

# --- is the response actually significant? ---
baseline_means = corrected[:, :, :20].mean(axis=2)   # (n_channels, n_trials)
response_means = corrected[:, :, 20:].mean(axis=2)
p_values, direction, significant = paired_response_test(baseline_means, response_means)

# --- z-score a whole signal against a fixed baseline period, detrending first ---
z = zscore_baseline(signal, baseline_start=0, baseline_end=200, detrend=True)

# --- match events from two independently-logged sources by nearest timestamp ---
matched = match_nearest_unique(source_timestamps, target_timestamps)

# --- downsample an irregular signal into 1-second bins ---
binned = bin_average(time, values, bin_edges=np.arange(0, 60, 1.0))
```

See [`notebooks/example_workflow.ipynb`](notebooks/example_workflow.ipynb) for a runnable demo of the windowing/summary/significance pipeline on a synthetic multi-channel signal.

## Project layout

```
signal-analytics-toolkit/
├── src/signal_analytics_toolkit/
│   ├── windows.py        # extract_event_windows, baseline_correct_windows
│   ├── summary.py         # zscore_baseline, linear_detrend, trial_average, window_auc
│   ├── significance.py    # paired_response_test, trial_proportion_test
│   ├── matching.py        # match_nearest_unique
│   └── binning.py         # bin_average, group_average
├── tests/                  # pytest, synthetic signals only
├── notebooks/               # runnable example workflow
├── pyproject.toml
└── requirements.txt
```

## Design notes

- **No signal source or domain assumptions.** Works on any 1D or (channels x time) numpy array — sensor logs, physiological traces, financial series — with the sampling rate and window lengths as caller-supplied arguments.
- **Edge handling is explicit.** `extract_event_windows` either drops events too close to a signal boundary to fit a full window, or NaN-pads them — chosen by the caller via `drop_incomplete`, rather than silently truncating.
- **Two significance-testing designs, not one.** `paired_response_test` suits larger trial counts where a single across-trial test has power; `trial_proportion_test` suits small trial counts by testing each trial individually and voting — matching how significance testing actually gets chosen in practice depending on sample size.
- **`match_nearest_unique` is greedy, not globally optimal.** It processes targets in the order given and locks in the nearest available match at each step; for most reconciliation tasks (aligning two independently-timestamped logs) that's the right trade-off against an expensive optimal bipartite matching.
- **`np.trapz`/`np.trapezoid` compatibility handled internally.** `window_auc` works across numpy versions that renamed the function.

## Testing

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
