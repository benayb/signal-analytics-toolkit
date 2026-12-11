import numpy as np
import matplotlib.pyplot as plt
from signal_analytics_toolkit import plot_event_heatmap, plot_cluster_profiles
import pytest


def test_plot_event_heatmap_2d_and_3d_export(tmp_path):
    time = np.linspace(-1.0, 3.0, 40)
    windows_3d = np.random.default_rng(0).normal(0, 1, size=(12, 5, 40))
    out_file = tmp_path / "heatmap.png"

    fig, (ax_heat, ax_trace) = plot_event_heatmap(
        windows_3d,
        time=time,
        sort_window=(0.0, 3.0),
        save_path=str(out_file),
    )
    assert out_file.exists() and out_file.stat().st_size > 0
    plt.close(fig)

    # Also test 2D trial-averaged input without sorting
    fig2, _ = plot_event_heatmap(windows_3d.mean(axis=1), time=time, sort_window=None)
    plt.close(fig2)

    with pytest.raises(ValueError):
        plot_event_heatmap(np.zeros(40), time=time)  # 1D invalid


def test_plot_cluster_profiles_renders_and_saves(tmp_path):
    time = np.linspace(-1.0, 3.0, 40)
    profiles = np.random.default_rng(1).normal(0, 1, size=(9, 40))
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, -1])  # includes -1 ignored channel
    out_file = tmp_path / "clusters.png"

    fig, axes = plot_cluster_profiles(profiles, labels=labels, time=time, save_path=str(out_file))
    assert len(axes) == 3
    assert out_file.exists() and out_file.stat().st_size > 0
    plt.close(fig)