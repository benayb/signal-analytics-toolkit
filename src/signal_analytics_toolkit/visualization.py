from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def plot_event_heatmap(
    windows: np.ndarray,
    time: np.ndarray,
    sort_window: tuple[float, float] | None = (0.0, None),
    vlim: tuple[float, float] | None = None,
    cmap: str = "RdBu_r",
    title: str = "Event-Locked Population Response",
    ylabel: str = "Channel (sorted)",
    cbar_label: str = "Normalized Response (Z)",
    save_path: str | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Plot a sorted channel-by-time heatmap paired with population mean ± SEM trace.

    Parameters
    ----------
    windows : np.ndarray
        Event-aligned windows of shape ``(n_channels, n_trials, n_time)`` or
        trial-averaged matrix of shape ``(n_channels, n_time)``.
    time : np.ndarray
        1D time axis in seconds relative to event onset (``t = 0``).
    sort_window : tuple[float, float] or None, default=(0.0, None)
        Time window ``(t_start, t_end)`` used to sort channels by mean response
        magnitude. Pass ``None`` to preserve original channel order.
    vlim : tuple[float, float] or None, default=None
        Symmetric or custom ``(vmin, vmax)`` color limits. Defaults to 98th percentile.
    save_path : str or None, default=None
        Optional file path to export the figure (e.g. ``"assets/population_summary.png"``).
    """
    arr = np.asarray(windows, dtype=float)
    if arr.ndim == 3:
        mean_mat = np.nanmean(arr, axis=1)  # (n_channels, n_time)
    elif arr.ndim == 2:
        mean_mat = arr.copy()
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")

    # Sort channels by response magnitude in the specified post-event window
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

    fig = plt.figure(figsize=(8, 6), constrained_layout=True)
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
    ax_heat.axvline(0, color="k", linestyle="--", linewidth=1.2)
    ax_heat.set_ylabel(ylabel)
    ax_heat.set_title(title, fontweight="bold")
    plt.setp(ax_heat.get_xticklabels(), visible=False)
    fig.colorbar(im, cax=ax_cbar, label=cbar_label)

    # Population mean ± SEM across channels
    pop_mean = np.nanmean(mean_mat, axis=0)
    n_valid = np.sum(~np.isnan(mean_mat), axis=0)
    pop_sem = np.nanstd(mean_mat, axis=0) / np.sqrt(np.maximum(n_valid, 1))

    ax_trace.plot(time, pop_mean, color="#1f2937", linewidth=1.8)
    ax_trace.fill_between(time, pop_mean - pop_sem, pop_mean + pop_sem, color="#3b82f6", alpha=0.25)
    ax_trace.axhline(0, color="gray", linestyle=":", linewidth=1.0)
    ax_trace.axvline(0, color="k", linestyle="--", linewidth=1.2)
    ax_trace.set_xlabel("Time relative to event (s)")
    ax_trace.set_ylabel("Mean ± SEM")
    ax_trace.spines["top"].set_visible(False)
    ax_trace.spines["right"].set_visible(False)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, (ax_heat, ax_trace)


def plot_cluster_profiles(
    profiles: np.ndarray,
    labels: np.ndarray,
    time: np.ndarray,
    save_path: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot mean ± SEM response trajectories for each discovered cluster archetype."""
    valid_clusters = sorted(c for c in np.unique(labels) if c >= 0)
    n_clusters = len(valid_clusters)

    fig, axes = plt.subplots(
        1, n_clusters, figsize=(3.5 * n_clusters, 3.2), sharex=True, sharey=True, constrained_layout=True
    )
    if n_clusters == 1:
        axes = np.array([axes])

    palette = plt.cm.tab10.colors

    for idx, cid in enumerate(valid_clusters):
        ax = axes[idx]
        sub = profiles[labels == cid]
        mean = np.nanmean(sub, axis=0)
        sem = np.nanstd(sub, axis=0) / np.sqrt(sub.shape[0])
        color = palette[idx % len(palette)]

        ax.plot(time, mean, color=color, linewidth=2.0)
        ax.fill_between(time, mean - sem, mean + sem, color=color, alpha=0.22)
        ax.axvline(0, color="k", linestyle="--", linewidth=1.0)
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(f"Archetype {cid + 1} (n={sub.shape[0]})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)")
        if idx == 0:
            ax.set_ylabel("Normalized Response (Z)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, axes