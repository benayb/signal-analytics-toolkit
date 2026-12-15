from __future__ import annotations

import io
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.edgecolor": "none",
        "axes.edgecolor": "#64748b",
        "axes.labelcolor": "#e2e8f0",
        "axes.titlecolor": "#f8fafc",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#e2e8f0",
    }
)

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import signal_analytics_toolkit as sa

st.set_page_config(
    page_title="Signal Analytics Toolkit",
    page_icon="📈",
    layout="wide",
)

st.title("Peri-Event Multi-Trace Signal Analyzer")
st.caption(
    "Upload a multi-trace time-series CSV (or use the built-in synthetic generator) "
    "to filter and normalize raw signals, extract event-locked windows, run statistical tests, and cluster event onset responses."
)


# ---------------------------------------------------------------------------
# Helper: Generate downloadable sample CSV so users can test drag-and-drop
# ---------------------------------------------------------------------------
@st.cache_data
def build_sample_csv(seed: int = 0) -> bytes:
    rec = sa.simulate_multichannel_recording(
        n_channels=15, duration=90.0, fs=20.0, n_events=8, seed=seed
    )
    df = pd.DataFrame(rec.signal.T, columns=[f"ch_{i:02d}" for i in range(rec.signal.shape[0])])
    df.insert(0, "time", rec.time)
    event_col = np.zeros(len(rec.time), dtype=int)
    event_col[rec.event_indices] = 1
    df["event"] = event_col
    return df.to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Sidebar: Data Source & Pipeline Parameters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Data Input")
    data_mode = st.radio(
        "Source",
        ["Upload CSV", "Synthetic Demo Recording"],
        index=0,
    )

    uploaded_file = None
    if data_mode == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Drop your time-series CSV here",
            type=["csv"],
            help=(
                "Expected format: rows = time samples, columns = numeric signal channels, "
                "plus a time column and a binary/integer event trigger column."
            ),
        )
        st.download_button(
            label="⬇️ Download Sample CSV",
            data=build_sample_csv(),
            file_name="sample_multichannel_recording.csv",
            mime="text/csv",
            width='stretch'
        )
    
    st.divider()
    st.header("2. Labels & Units")

    entity_label = st.selectbox(
    "Signal label",
    options=[
        "Channels",   # Raw electrodes, LFP, EEG, EMG, multi-channel probes
        "Cells",      # Calcium imaging ROIs, segmented somas
        "Units",      # Spike-sorted single/multi-units
        "ROIs",       # General imaging regions of interest
        "Electrodes", # Surface or intracranial contacts
        "Sensors",    # Physical / physiological transducers
        "Trials",     # Single-channel repeated trials stacked as rows
        "Signals",    # Generic fallback for any time series
    ],
    index=0,
    accept_new_options=True,
    help="What each signal column in your CSV represents.",
    )

    signal_unit = st.selectbox(
        "Signal unit",
        options=["ΔF/F", "Hz", "µV", "mV", "other"],
        index=0,
        accept_new_options=True,
        help="Unit of the uploaded values (e.g., µV, ΔF/F, Hz, mV).",
    )

    if signal_unit == "other":
        signal_unit = st.text_input(
            "Specify custom signal unit",
            value="a.u.",
            help="Enter a custom unit string for your uploaded values (e.g., 'a.u.', 'V').",
        )

    st.divider()
    st.header("3. Signal Processing")
    apply_bandpass = st.checkbox("Zero-phase Butterworth bandpass", value=True)
    col_bp1, col_bp2 = st.columns(2)
    lowcut = col_bp1.number_input("Lowcut (Hz)", min_value=0.01, value=0.15, step=0.05)
    highcut = col_bp2.number_input("Highcut (Hz)", min_value=0.1, value=8.0, step=0.5)

    apply_smooth = st.checkbox("Savitzky-Golay smoothing", value=True)
    smooth_win = st.slider("Smoothing window (odd samples)", min_value=3, max_value=31, value=7, step=2)

    apply_zscore = st.checkbox(
        "Z-score full continuous trace",
        value=False,
        help="Standardizes each trace across the full recording (mean = 0, SD = 1) before event slicing.",
    )

    st.divider()
    st.header("4. Event Windowing")
    pre_sec = st.number_input("Pre-event baseline (s)", min_value=0.1, value=1.0, step=0.25)
    post_sec = st.number_input("Post-event window (s)", min_value=0.2, value=4.0, step=0.5)
    apply_baseline = st.checkbox(
        "Subtract pre-event baseline",
        value=True,
        help="Centers each event window so its pre-event baseline period averages to 0.",
    )

    st.divider()
    st.header("5. Clustering")
    only_sig = st.checkbox(
        f"Cluster only significant {entity_label.lower()} (p < 0.05)",
        value=True,
    )
    k_min, k_max = st.slider(
        "Candidate cluster range (k)",
        min_value=2,
        max_value=8,
        value=(2, 5),
    )

# ---------------------------------------------------------------------------
# Load Data (Uploaded CSV vs. Synthetic Recording)
# ---------------------------------------------------------------------------
signal: np.ndarray
time: np.ndarray
fs: float
event_indices: np.ndarray
channel_names: list[str]

if data_mode == "Upload CSV":
    if uploaded_file is None:
        st.info(
            "← **Upload a CSV file** in the sidebar to begin analysis.  \n "
            "Click **Download Sample CSV** to test the expected format."
        )
        with st.expander("Expected CSV Format", expanded=True):
            st.markdown(
                """
                - **Rows:** Sequential time samples (uniformly sampled).
                - **Time column:** Seconds (e.g. `time`, `timestamp`, `t`). If omitted, sampling rate `fs` is entered manually.
                - **Event column:** Trigger column where rising transitions (`0 -> 1`) or non-zero entries mark event onsets.
                - **Signal columns:** Any remaining numeric columns are treated as channels (`n_channels × n_time`).
                """
            )
        st.stop()

    raw_bytes = uploaded_file.getvalue()
    df = pd.read_csv(io.BytesIO(raw_bytes))

    with st.expander("Column Mapping & Preview", expanded=True):
        st.dataframe(df.head(8), width='stretch')
        all_cols = list(df.columns)
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)

        c1, c2, c3 = st.columns(3)
        default_time = next((c for c in all_cols if c.lower() in {"time", "t", "timestamp", "seconds"}), "<None>")
        time_col = c1.selectbox("Time column", ["<None>"] + numeric_cols, index=(["<None>"] + numeric_cols).index(default_time) if default_time in numeric_cols else 0)

        default_event = next((c for c in all_cols if "event" in c.lower() or "trigger" in c.lower() or "stim" in c.lower()), "<None>")
        event_col = c2.selectbox("Event trigger column", ["<None>"] + all_cols, index=(["<None>"] + all_cols).index(default_event) if default_event in all_cols else 0)

        if time_col != "<None>":
            time = df[time_col].to_numpy(dtype=float)
            dt = float(np.median(np.diff(time)))
            fs = round(1.0 / dt, 4) if dt > 0 else 20.0
            c3.metric("Inferred Sampling Rate (fs)", f"{fs} Hz")
        else:
            fs = float(c3.number_input("Sampling rate fs (Hz)", min_value=0.1, value=20.0, step=1.0))
            time = np.arange(len(df), dtype=float) / fs

        excluded = {time_col, event_col}
        candidate_channels = [c for c in numeric_cols if c not in excluded]
        channel_names = st.multiselect(
            "Signal channels to analyze",
            options=candidate_channels,
            default=candidate_channels,
        )

        if not channel_names:
            st.error("Please select at least one numeric signal channel.")
            st.stop()

        signal = df[channel_names].to_numpy(dtype=float).T  # (n_channels, n_time)

        # Parse event indices from trigger column or manual list
        if event_col != "<None>":
            trig = df[event_col]
            if pd.api.types.is_bool_dtype(trig):
                vals = trig.to_numpy(dtype=int)
            elif pd.api.types.is_numeric_dtype(trig):
                vals = (trig.fillna(0).to_numpy(dtype=float) > 0).astype(int)
            else:
                vals = (trig.notna() & (trig.astype(str).str.strip() != "")).astype(int).to_numpy()

            # Rising edges (0 -> 1), plus index 0 if already 1
            rising = np.flatnonzero((vals[1:] == 1) & (vals[:-1] == 0)) + 1
            if len(vals) > 0 and vals[0] == 1:
                rising = np.concatenate([[0], rising])
            event_indices = rising
        else:
            manual_events = st.text_input(
                "No event column selected — enter comma-separated event times (s) or sample indices:",
                value="10, 25, 40, 55, 70",
            )
            parsed = [float(x.strip()) for x in manual_events.split(",") if x.strip()]
            event_indices = np.array([int(round(v * fs)) for v in parsed], dtype=int)

else:
    rec = sa.simulate_multichannel_recording(
        n_channels=30, duration=150.0, fs=20.0, n_events=12, seed=0
    )
    signal = rec.signal
    time = rec.time
    fs = rec.fs
    event_indices = rec.event_indices
    channel_names = [f"ch_{i:02d}" for i in range(signal.shape[0])]


# ---------------------------------------------------------------------------
# Run Signal Processing & Windowing Pipeline
# ---------------------------------------------------------------------------
n_channels, n_time = signal.shape
cleaned = signal.copy()

try:
    if apply_bandpass:
        nyquist = 0.5 * fs
        if highcut >= nyquist:
            st.warning(f"Highcut ({highcut} Hz) >= Nyquist ({nyquist:.2f} Hz). Clamping to {nyquist * 0.9:.2f} Hz.")
            highcut = nyquist * 0.9
        cleaned = sa.bandpass_filter(cleaned, lowcut=lowcut, highcut=highcut, fs=fs)

    if apply_smooth:
        polyorder = min(2, smooth_win - 1)
        cleaned = sa.smooth_signal(cleaned, window_length=int(smooth_win), polyorder=polyorder)
    
    if apply_zscore:
        cleaned = sa.zscore_traces(cleaned, axis=-1)
        signal_unit = "z-score"

except ValueError as err:
    st.error(f"Processing error: {err}")
    st.stop()

pre_samples = max(1, int(round(pre_sec * fs)))
post_samples = max(1, int(round(post_sec * fs)))

if len(event_indices) == 0:
    st.error("No events detected. Check your event trigger column or event times.")
    st.stop()

windows = sa.extract_event_windows(
    cleaned,
    event_indices=event_indices,
    pre_samples=pre_samples,
    post_samples=post_samples,
    drop_incomplete=True,
)

if windows.shape[1] == 0:
    st.error(
        "All events fell too close to recording boundaries for the chosen pre/post window lengths. "
        "Reduce pre/post window durations."
    )
    st.stop()

corrected = (
    sa.baseline_correct_windows(windows, baseline_samples=pre_samples)
    if apply_baseline
    else windows.copy()
)
window_t = (np.arange(pre_samples + post_samples) - pre_samples) / fs
n_usable_events = corrected.shape[1]


# ---------------------------------------------------------------------------
# KPI Summary Banner
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric(entity_label, n_channels)
m2.metric("Sampling Rate", f"{fs:.2f} Hz")
m3.metric("Usable Events", f"{n_usable_events} / {len(event_indices)}")
m4.metric("Window Length", f"{pre_sec + post_sec:.2f} s")

# ---------------------------------------------------------------------------
# Tabbed Diagnostic Views
# ---------------------------------------------------------------------------
tab_trace, tab_pop, tab_stats, tab_cluster = st.tabs(
    [
        "1. Continuous Trace",
        "2. Population Heatmap",
        "3. Significance Statistics",
        "4. Clustering",
    ]
)

with tab_trace:
    selected_ch = st.selectbox(f"Inspect {entity_label.lower().rstrip('s')}", options=channel_names, index=0)
    ch_idx = channel_names.index(selected_ch)

    raw_display = sa.zscore_traces(signal[ch_idx]) if apply_zscore else signal[ch_idx]

    fig_trace, ax = plt.subplots(figsize=(13, 3.2))
    ax.plot(time, raw_display, color="#64748b", alpha=0.65, linewidth=0.9, label="Raw")
    ax.plot(time, cleaned[ch_idx], color="#38bdf8", linewidth=1.3, label="Processed")
    for idx in event_indices:
        if 0 <= idx < len(time):
            ax.axvline(time[idx], color="#f87171", linestyle="--", alpha=0.45, linewidth=1.0)
    ax.set_title(f"{selected_ch} — Raw vs. Processed Recording with Event Onsets", fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"Amplitude ({signal_unit})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", labelcolor="#e6edf3")
    st.pyplot(fig_trace)
    plt.close(fig_trace)

with tab_pop:
    fig_heat, _ = sa.plot_event_heatmap(
        corrected,
        time=window_t,
        sort_window=(0.0, float(post_sec)),
        title=f"Event-Locked {entity_label} Response (Sorted by Post-Event Mean)",
        entity_label=entity_label,
        signal_unit=signal_unit,
        time_unit="s",
        dark_mode=True,
    )
    st.pyplot(fig_heat)
    plt.close(fig_heat)

with tab_stats:
    unit_lower = entity_label.lower()
    unit_singular = unit_lower[:-1] if unit_lower.endswith("s") else unit_lower

    baseline_means = corrected[:, :, :pre_samples].mean(axis=2)
    response_means = corrected[:, :, pre_samples:].mean(axis=2)
    auc = sa.window_auc(corrected[:, :, pre_samples:], dx=1.0 / fs)

    if n_usable_events >= 2:
        p_vals, direction, significant = sa.paired_response_test(baseline_means, response_means)
    else:
        p_vals = np.full(n_channels, np.nan)
        direction = np.zeros(n_channels, dtype=int)
        significant = np.ones(n_channels, dtype=bool)
        st.info("Paired statistical testing requires at least 2 usable events.")

    st.subheader(f"Significant {entity_label} (p < 0.05): {int(significant.sum())} / {n_channels}")

    results_df = pd.DataFrame(
        {
            unit_singular: channel_names,
            f"mean_baseline ({signal_unit})": baseline_means.mean(axis=1),
            f"mean_response ({signal_unit})": response_means.mean(axis=1),
            f"mean_auc ({signal_unit}·s)": auc.mean(axis=1),
            "p_value": p_vals,
            "direction": np.where(
                direction > 0, "increased (+)", np.where(direction < 0, "decreased (-)", "none")
            ),
            "significant": significant,
        }
    ).sort_values("p_value", na_position="last")

    st.dataframe(results_df, width='stretch')
    st.download_button(
        label=f"⬇️ Download {entity_label} Statistics CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{unit_lower}_significance_results.csv",
        mime="text/csv",
    )

with tab_cluster:
    unit_lower = entity_label.lower()
    mask = significant if (only_sig and significant.sum() >= k_max + 1) else np.ones(n_channels, dtype=bool)
    if only_sig and significant.sum() < k_max + 1:
        st.info(f"Fewer significant {unit_lower} than max k; clustering across all {unit_lower} instead.")

    mean_profiles, _ = sa.trial_average(corrected[mask], axis=1)
    selected_names = [name for name, keep in zip(channel_names, mask) if keep]

    if mean_profiles.shape[0] <= k_min:
        st.warning(f"Need more than {k_min} {unit_lower} to run clustering (currently {mean_profiles.shape[0]}).")
    else:
        effective_k_max = min(k_max, mean_profiles.shape[0] - 1)
        cluster_res = sa.cluster_response_profiles(
            mean_profiles,
            k_range=(k_min, effective_k_max),
            n_components=0.90,
        )

        st.markdown(
            f"**Optimal Clusters:** `{cluster_res.n_clusters}` &nbsp;|&nbsp; "
            f"**Mean Silhouette Score:** `{cluster_res.silhouette:.3f}`"
        )

        fig_clust, _ = sa.plot_cluster_profiles(
            mean_profiles,
            labels=cluster_res.labels,
            time=window_t,
            signal_unit=signal_unit,
            time_unit="s",
            dark_mode=True,
        )
        st.pyplot(fig_clust)
        plt.close(fig_clust)

        assign_df = pd.DataFrame(
            {
                unit_lower.rstrip("s"): selected_names,
                "cluster_archetype": cluster_res.labels,
            }
        )
        st.download_button(
            label=f"⬇️ Download {entity_label} Cluster Assignments CSV",
            data=assign_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{unit_lower}_cluster_assignments.csv",
            mime="text/csv",
        )