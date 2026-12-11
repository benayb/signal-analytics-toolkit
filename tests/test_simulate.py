from signal_analytics_toolkit.simulate import simulate_multichannel_recording, SyntheticRecording


def test_simulate_multichannel_recording_structure_and_reproducibility():
    rec1 = simulate_multichannel_recording(
        n_channels=15,
        duration=60.0,
        fs=20.0,
        n_events=6,
        line_noise_freq=50.0,
        line_noise_amp=0.5,
        seed=123,
    )
    rec2 = simulate_multichannel_recording(
        n_channels=15,
        duration=60.0,
        fs=20.0,
        n_events=6,
        line_noise_freq=50.0,
        line_noise_amp=0.5,
        seed=123,
    )

    assert isinstance(rec1, SyntheticRecording)
    assert rec1.signal.shape == (15, 1200)
    assert rec1.time.shape == (1200,)
    assert len(rec1.event_indices) == 6
    assert len(rec1.event_times) == 6
    assert set(np.unique(rec1.labels)) == {0, 1, 2}
    assert np.array_equal(rec1.signal, rec2.signal)
    assert np.array_equal(rec1.event_indices, rec2.event_indices)