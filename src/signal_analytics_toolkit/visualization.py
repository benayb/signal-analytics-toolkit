from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

def _theme_colors(dark_mode: bool) -> dict[str, str]:
    if dark_mode:
        return {
            "event": "#f8fafc",   # Crisp light dashed line at t = 0
            "zero": "#64748b",    # Subtle slate dotted zero line
            "trace": "#f8fafc",   # High-contrast mean trace
            "fill": "#38bdf8",    # Sky-blue SEM shading
            "text": "#f8fafc",    # Titles and axis labels
            "muted": "#94a3b8",   # Tick labels
            "spine": "#475569",   # Axis border spines
        }
    return {
        "event": "#0f172a",
        "zero": "#94a3b8",
        "trace": "#1f2937",
        "fill": "#3b82f6",
        "text": "#0f172a",
        "muted": "#475569",
        "spine": "#cbd5e1",
    }

def _format_cbar_label(signal_unit: str) -> str:
    if signal_unit == "z-score":
        return "Normalized Response (z-score)"
    elif signal_unit in ["ΔF/F", "dF/F"]:
        return "Normalized Response (ΔF/F)"
    elif signal_unit in ["Hz", "µV", "a.u."]:
        return f"Response ({signal_unit})"
    return f"Response ({signal_unit})"

def plot_event_heatmap(
    windows: np.ndarray,
    time: np.ndarray,
    sort_window: tuple[float, float] | None = (0.0, None),
    vlim: tuple[float, float] | None = None,
    cmap: str = "RdBu_r",
    title: str = "Event-Locked Population Response",
    entity_label: str = "Signals",
    signal_unit: str = "z-score",
    time_unit: str = "s",
    ylabel: str | None = None,
    cbar_label: str | None = None,
    save_path: str | None = None,
    dark_mode: bool = True,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Plot a sorted trace-by-time heatmap paired with population mean ± SEM trace.

    Parameters
    ----------
    windows : np.ndarray
        Event-aligned windows of shape ``(n_traces, n_trials, n_time)`` or
        trial-averaged matrix of shape ``(n_traces, n_time)``.
    time : np.ndarray
        1D time axis relative to event onset (``t = 0``).
    sort_window : tuple[float, float] or None, default=(0.0, None)
        Time window ``(t_start, t_end)`` used to sort rows by mean response
        magnitude. Pass ``None`` to preserve original row order.
    vlim : tuple[float, float] or None, default=None
        Symmetric or custom ``(vmin, vmax)`` color limits. Defaults to 98th percentile.
    cmap : str, default="RdBu_r"
        Matplotlib colormap name for the heatmap.
    title : str, default="Event-Locked Population Response"
        Figure title.
    entity_label : str, default="Signals"
        Entity name for heatmap rows (e.g., ``"Cells"``, ``"Channels"``,
        ``"Units"``, ``"Trials"``, or ``"Sensors"``).
    signal_unit : str, default="z-score"
        Unit of the recorded signal (e.g., ``"z-score"``, ``"ΔF/F"``,
        ``"Hz"``, ``"µV"``, or ``"a.u."``).
    time_unit : str, default="s"
        Time axis unit (e.g., ``"s"`` or ``"ms"``).
    ylabel : str or None, default=None
        Optional explicit override for the heatmap y-axis label.
    cbar_label : str or None, default=None
        Optional explicit override for the colorbar label.
    save_path : str or None, default=None
        Optional file path to export the figure (e.g. ``"assets/population_summary.png"``).
    dark_mode : bool, default=True
        Use high-contrast light foreground colors for dark backgrounds.
    """
    arr = np.asarray(windows, dtype=float)
    if arr.ndim == 3:
        mean_mat = np.nanmean(arr, axis=1)  # (n_traces, n_time)
    elif arr.ndim == 2:
        mean_mat = arr.copy()
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")

    # Sort rows by response magnitude in the specified post-event window
    if sort_window is not None:
        t0 = time[0] if sort_window[0] is None else sort_window[0]
        t1 = time[-1] if sort_window[1] is None else sort_window[1]
        mask = (time >= t0) & (time <= t1)
        scores = np.nanmean(mean_mat[:, mask], axis=1)
        order = np.argsort(scores)[::-1]
        mean_mat = mean_mat[order]

    if vlim is None:
        bound = float(np.nanpercentile(np.abs(mean_mat), 98))
        vlim = (-bound, bound) if bound > 0 else (-1.0, 1.0)

    resolved_ylabel = (
        ylabel
        if ylabel is not None
        else (f"{entity_label} (sorted)" if sort_window is not None else entity_label)
    )
    resolved_cbar = (
        cbar_label if cbar_label is not None else _format_cbar_label(signal_unit)
    )

    colors = _theme_colors(dark_mode)

    fig = plt.figure(figsize=(6, 4), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[3, 1.3], width_ratios=[40, 1])

    ax_heat = fig.add_subplot(gs[0, 0])
    ax_cbar = fig.add_subplot(gs[0, 1])
    ax_trace = fig.add_subplot(gs[1, 0], sharex=ax_heat)

    im = ax_heat.imshow(
        mean_mat,
        aspect="auto",
        interpolation="nearest",
        extent=[time[0], time[-1], mean_mat.shape[0], 0],
        cmap=cmap,
        vmin=vlim[0],
        vmax=vlim[1],
    )
    ax_heat.axvline(0, color=colors["event"], linestyle="--", linewidth=1.2)
    ax_heat.set_ylabel(resolved_ylabel, color=colors["text"])
    ax_heat.set_title(title, fontweight="bold", color=colors["text"])
    ax_heat.tick_params(colors=colors["muted"])
    plt.setp(ax_heat.get_xticklabels(), visible=False)
    for spine in ax_heat.spines.values():
        spine.set_color(colors["spine"])

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label(resolved_cbar, color=colors["text"])
    cbar.ax.tick_params(colors=colors["muted"])
    cbar.outline.set_edgecolor(colors["spine"])

    # Population mean ± SEM across rows
    pop_mean = np.nanmean(mean_mat, axis=0)
    n_valid = np.sum(~np.isnan(mean_mat), axis=0)
    pop_sem = np.nanstd(mean_mat, axis=0) / np.sqrt(np.maximum(n_valid, 1))

    ax_trace.plot(time, pop_mean, color=colors["trace"], linewidth=1.8)
    ax_trace.fill_between(time, pop_mean - pop_sem, pop_mean + pop_sem, color=colors["fill"], alpha=0.25)
    ax_trace.axhline(0, color=colors["zero"], linestyle=":", linewidth=1.0)
    ax_trace.axvline(0, color=colors["event"], linestyle="--", linewidth=1.2)

    ax_trace.set_xlabel(f"Time relative to event ({time_unit})", color=colors["text"])
    ax_trace.set_ylabel(f"Mean ± SEM ({signal_unit})", color=colors["text"])
    ax_trace.tick_params(colors=colors["muted"])
    ax_trace.spines["top"].set_visible(False)
    ax_trace.spines["right"].set_visible(False)
    ax_trace.spines["bottom"].set_color(colors["spine"])
    ax_trace.spines["left"].set_color(colors["spine"])

    fig.patch.set_facecolor("none")
    for ax in (ax_heat, ax_cbar, ax_trace):
        ax.set_facecolor("none")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)

    return fig, (ax_heat, ax_trace)

def plot_cluster_profiles(
    profiles: np.ndarray,
    labels: np.ndarray,
    time: np.ndarray,
    signal_unit: str = "z-score",
    time_unit: str = "s",
    ylabel: str | None = None,
    save_path: str | None = None,
    dark_mode: bool = False,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot mean ± SEM response trajectories for each discovered cluster."""
    valid_clusters = sorted(c for c in np.unique(labels) if c >= 0)
    n_clusters = len(valid_clusters)
    if n_clusters == 0:
        raise ValueError("No valid clusters found (all labels < 0).")

    resolved_ylabel = (
        ylabel if ylabel is not None else _format_cbar_label(signal_unit)
    )

    fig, axes = plt.subplots(
        1,
        n_clusters,
        figsize=(3.5 * n_clusters, 3.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    if n_clusters == 1:
        axes = np.array([axes])
    
    theme = _theme_colors(dark_mode)
    palette = (
        ["#38bdf8", "#fb7185", "#4ade80", "#facc15", "#c084fc", "#fb923c", "#2dd4bf", "#f472b6"]
        if dark_mode
        else plt.cm.tab10.colors
    )

    for idx, cid in enumerate(valid_clusters):
        ax = axes[idx]
        sub = profiles[labels == cid]
        mean = np.nanmean(sub, axis=0)
        n_valid = np.sum(~np.isnan(sub), axis=0)
        sem = np.nanstd(sub, axis=0) / np.sqrt(np.maximum(n_valid, 1))
        color = palette[idx % len(palette)]

        ax.plot(time, mean, color=color, linewidth=2.0)
        ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.22)
        ax.axvline(0, color=theme["event"], linestyle="--", linewidth=1.0)
        ax.axhline(0, color=theme["zero"], linestyle=":", linewidth=0.9)

        ax.set_title(
            f"Cluster {cid + 1} (n={sub.shape[0]})",
            fontsize=10,
            fontweight="bold",
            color=theme["text"],
        )
        ax.set_xlabel(f"Time ({time_unit})", color=theme["text"])
        if idx == 0:
            ax.set_ylabel(resolved_ylabel, color=theme["text"])

        ax.tick_params(colors=theme["muted"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(theme["spine"])
        ax.spines["left"].set_color(theme["spine"])
        ax.set_facecolor("none")

    fig.patch.set_facecolor("none")

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", transparent=True)

    return fig, axes