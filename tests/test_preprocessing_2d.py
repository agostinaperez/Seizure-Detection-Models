from pathlib import Path

import numpy as np

import src.preprocessing as pp
from src.config import (
    N_CHANNELS,
    STFT_FMAX,
    STFT_FMIN,
    STFT_HOP,
    STFT_NPERSEG,
    STFT_POWER_REFERENCE_V2,
    STFT_SCALING,
    STFT_WINDOW,
    WIN_SAMPLES,
)
from src.preprocessing import (
    VALID_CHANNELS,
    apply_scaler,
    preprocess_train_data,
    spectrogram_shape,
    stft_log_power,
)


def test_spectrogram_shape_is_consistent():
    f, t = spectrogram_shape()
    assert f == 50  # bins 1..50 Hz; el bin DC queda fuera
    assert t == 9


def test_stft_log_power_shape_and_finiteness():
    windows = np.random.randn(4, N_CHANNELS, WIN_SAMPLES).astype(np.float32)
    specs = stft_log_power(windows)
    assert specs.shape == (4, N_CHANNELS, *spectrogram_shape())
    assert specs.dtype == np.float32
    assert np.isfinite(specs).all()
    # log-potencia relativa >= 0 porque log1p(P / P_ref), P >= 0.
    assert (specs >= 0).all()


def test_stft_log_power_matches_spectrogram_shape():
    f, t = spectrogram_shape()
    windows = np.random.randn(2, N_CHANNELS, WIN_SAMPLES).astype(np.float32)
    specs = stft_log_power(windows)
    assert (specs.shape[2], specs.shape[3]) == (f, t)


def test_stft_log_power_preserves_the_dominant_frequency():
    fs = 256
    time = np.arange(WIN_SAMPLES) / fs
    windows = (1e-3 * np.sin(2 * np.pi * 10 * time))[None, None, :].astype(np.float32)

    specs = stft_log_power(windows, fs=fs)

    mean_by_frequency = specs[0, 0].mean(axis=-1)
    # El bin DC se recorta: la frecuencia de 10 Hz está en el índice de salida 9.
    assert int(np.argmax(mean_by_frequency)) == 9
    assert float(mean_by_frequency[9]) > 0.0


def test_stft_uses_dimensionless_log_power_and_excludes_dc():
    fs = 256
    time = np.arange(WIN_SAMPLES) / fs
    windows = (10e-6 * np.sin(2 * np.pi * 10 * time))[None, None, :].astype(np.float32)
    specs = stft_log_power(windows, fs=fs)

    freqs, _, zxx = pp.scipy.signal.stft(
        windows,
        fs=fs,
        window=STFT_WINDOW,
        nperseg=STFT_NPERSEG,
        noverlap=STFT_NPERSEG - STFT_HOP,
        nfft=STFT_NPERSEG,
        detrend=False,
        return_onesided=True,
        boundary=None,
        padded=False,
        axis=-1,
        scaling=STFT_SCALING,
    )
    expected_freqs = (freqs >= STFT_FMIN) & (freqs <= STFT_FMAX)
    expected = np.log1p(np.abs(zxx[:, :, expected_freqs, :]) ** 2 / STFT_POWER_REFERENCE_V2)

    assert specs.shape[2] == 50
    np.testing.assert_allclose(specs, expected.astype(np.float32), rtol=1e-6, atol=1e-7)
    # A 10 µV sine has a peak near 5 µV with spectrum scaling; the reference makes
    # the log non-linear (unlike log1p of a value expressed directly in volts).
    peak_log_power = float(specs[0, 0, 9].max())  # output bin index 9 is 10 Hz
    assert peak_log_power > 1.0


def test_process_edf_2d_reuses_1d_windows_labels_and_starts(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.edf"
    path.touch()
    raw = np.random.default_rng(7).normal(size=(N_CHANNELS, 5000))
    monkeypatch.setattr(pp, "load_16_channels", lambda *args, **kwargs: (raw, None))
    monkeypatch.setattr(pp, "filter_bandpass", lambda data, **kwargs: data)

    one_d = pp.process_edf(path, [(2, 4)], do_scale=False)
    two_d = pp.process_edf_2d(path, [(2, 4)], do_scale=False)

    assert one_d["ok"] and two_d["ok"]
    np.testing.assert_array_equal(two_d["labels"], one_d["labels"])
    np.testing.assert_array_equal(two_d["starts"], one_d["starts"])
    np.testing.assert_allclose(two_d["windows"], stft_log_power(one_d["windows"]))


def test_training_stats_helper_handles_2d_representation(monkeypatch):
    monkeypatch.setattr(pp, "STATS_WINDOW_STRIDE", 1)
    specs = np.random.default_rng(4).normal(size=(2, N_CHANNELS, 6, 4)).astype(np.float32)

    def fake_processor(path, seizures, *, do_scale):
        assert do_scale is False
        return {"ok": True, "windows": specs, "labels": np.array([0, 1])}

    stats = preprocess_train_data(
        [Path("synthetic.edf")], {}, verbose=False, processor=fake_processor,
    )

    assert stats["n_files"] == 1
    assert stats["n_windows"] == 2
    assert stats["n_samples"] == 2 * 6 * 4
    assert stats["n_points"] == 2 * 6 * 4
    assert stats["median"].shape == (N_CHANNELS,)
    assert stats["iqr"].shape == (N_CHANNELS,)


def test_apply_scaler_handles_4d_specs():
    specs = np.random.randn(8, N_CHANNELS, 50, 9).astype(np.float32)
    median = np.random.randn(N_CHANNELS).astype(np.float32)
    iqr = np.abs(np.random.randn(N_CHANNELS)).astype(np.float32) + 1.0
    stats = {
        "channels": list(VALID_CHANNELS),
        "median": median,
        "iqr": iqr,
    }
    scaled = apply_scaler(specs, stats)
    assert scaled.shape == specs.shape

    median32 = median.reshape(N_CHANNELS, 1, 1)
    iqr32 = iqr.reshape(N_CHANNELS, 1, 1)
    expected = (specs - median32) / iqr32
    np.testing.assert_allclose(scaled, expected, rtol=1e-5, atol=1e-5)


def test_apply_scaler_noop_without_stats():
    specs = np.random.randn(2, N_CHANNELS, 50, 9).astype(np.float32)
    assert np.array_equal(apply_scaler(specs, None), specs)
