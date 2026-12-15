"""signal_analytics_toolkit

Generic building blocks for event-locked time-series analysis: given
one or more continuous signals and a list of event times, extract a
window around each event, correct it against a pre-event baseline,
and summarize the result across trials.

Applies to any repeated-trial signal-analysis setting: sensor
readings around a trigger, a market series around an announcement, a
physiological trace around a stimulus — anything with (signal, event
times) as input.


- simulate:       generate synthetic signals with repeated event-locked
                 responses, for testing and demonstration purposes
- windows:       extract fixed-length windows around a set of event
                 indices from a 1D or 2D (channels x time) signal, and
                 baseline-correct each window against its own
                 pre-event period
- summary:       z-score a signal against a baseline period (with an
                 optional linear-detrend step), and reduce a set of
                 windows to per-trial or across-trial summary
                 statistics (mean, SEM, area under curve)
- significance:  test whether a per-trial response differs
                 significantly from its baseline, at either the
                 across-trial or per-trial level
- matching:      one-to-one nearest-value matching between two arrays
- binning:       average values into fixed time bins, or by an
                 arbitrary group label
- processing:    bandpass, notch, and smoothing filters for 1D or 2D
                 signals and z-scoring
- clustering:    cluster response profiles across channels or trials
- visualization: heatmaps and cluster profile plots for visualizing
                 event-locked responses
"""

__version__ = "0.2.0"

from .simulate import simulate_multichannel_recording
from .windows import extract_event_windows, baseline_correct_windows
from .summary import zscore_baseline, linear_detrend, trial_average, window_auc
from .significance import paired_response_test, trial_proportion_test
from .matching import match_nearest_unique
from .binning import bin_average, group_average
from .processing import bandpass_filter, notch_filter, smooth_signal, zscore_traces
from .clustering import cluster_response_profiles
from .visualization import plot_event_heatmap, plot_cluster_profiles

__all__ = [
    "simulate_multichannel_recording",
    "extract_event_windows",
    "baseline_correct_windows",
    "linear_detrend",
    "trial_average",
    "window_auc",
    "paired_response_test",
    "trial_proportion_test",
    "match_nearest_unique",
    "bin_average",
    "group_average",
    "bandpass_filter",
    "notch_filter",
    "smooth_signal",
    "zscore_traces",
    "cluster_response_profiles",
    "plot_event_heatmap",
    "plot_cluster_profiles",
]

