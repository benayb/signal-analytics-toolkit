"""signal_analytics_toolkit

Generic building blocks for event-locked time-series analysis: given
one or more continuous signals and a list of event times, extract a
window around each event, correct it against a pre-event baseline,
and summarize the result across trials.

Applies to any repeated-trial signal-analysis setting: sensor
readings around a trigger, a market series around an announcement, a
physiological trace around a stimulus — anything with (signal, event
times) as input.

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
"""

__version__ = "0.2.0"

from .windows import extract_event_windows, baseline_correct_windows
from .summary import zscore_baseline, linear_detrend, trial_average, window_auc
from .significance import paired_response_test, trial_proportion_test
from .matching import match_nearest_unique
from .binning import bin_average, group_average

__all__ = [
    "extract_event_windows",
    "baseline_correct_windows",
    "zscore_baseline",
    "linear_detrend",
    "trial_average",
    "window_auc",
    "paired_response_test",
    "trial_proportion_test",
    "match_nearest_unique",
    "bin_average",
    "group_average",
]
