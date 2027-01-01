"""Tests de metadatos de protocolo (src/protocol.py)."""

import numpy as np
import pytest

from src.config import CHANNELS_TUEV, STFT_FMIN, STFT_POWER_REFERENCE_V2
from src.protocol import (
    preprocessing_config,
    scaler_id,
    split_id,
    stft_config,
    validate_checkpoint_scaler,
)


def _stats():
    return {
        "channels": list(CHANNELS_TUEV),
        "median": np.zeros(16, dtype=np.float64),
        "iqr": np.ones(16, dtype=np.float64),
        "scaler": "robust",
        "split_id": "some-split",
        "preprocessing_config": preprocessing_config(),
    }


def test_validate_checkpoint_scaler_ok():
    stats = _stats()
    stats["scaler_id"] = scaler_id(stats)
    checkpoint = {"scaler_id": stats["scaler_id"], "preprocessing_config": preprocessing_config()}
    validate_checkpoint_scaler(checkpoint, stats)  # no debe levantar


def test_validate_checkpoint_scaler_detects_tampered_median():
    stats = _stats()
    stats["scaler_id"] = scaler_id(stats)
    stats["median"][0] += 1.0  # altero la mediana después de calcular el id
    checkpoint = {"scaler_id": stats["scaler_id"], "preprocessing_config": preprocessing_config()}
    with pytest.raises(RuntimeError, match="corruptas"):
        validate_checkpoint_scaler(checkpoint, stats)


def test_validate_checkpoint_scaler_rejects_missing_scaler_id():
    stats = _stats()  # sin "scaler_id"
    checkpoint = {"scaler_id": "x", "preprocessing_config": preprocessing_config()}
    with pytest.raises(RuntimeError, match="scaler_id"):
        validate_checkpoint_scaler(checkpoint, stats)


def test_scaler_id_deterministic_and_sensitive():
    a = _stats()
    b = _stats()
    assert scaler_id(a) == scaler_id(b)
    b["median"][0] += 1.0
    assert scaler_id(a) != scaler_id(b)


def test_split_id_deterministic_and_distinct():
    s1 = {"train": ["a"], "val": ["b"], "test": ["c"]}
    s2 = {"train": ["a"], "val": ["b"], "test": ["d"]}
    assert split_id(s1) == split_id(s1)
    assert split_id(s1) != split_id(s2)


def test_stft_config_records_transform_options_and_library_version():
    config = stft_config()
    assert config["stft_nperseg"] == 256
    assert config["stft_noverlap"] == 128
    assert config["stft_nfft"] == 256
    assert config["stft_hop"] == 128
    assert config["stft_window"] == "hann"
    assert config["stft_fmin"] == STFT_FMIN == 0.5
    assert config["stft_scaling"] == "spectrum"
    assert config["stft_detrend"] is False
    assert config["stft_return_onesided"] is True
    assert config["stft_boundary"] is None
    assert config["stft_padded"] is False
    assert config["stft_quantity"] == "power_spectrum"
    assert config["stft_power_reference_v2"] == STFT_POWER_REFERENCE_V2
    assert config["stft_power_reference_units"] == "V^2"
    assert config["stft_transform"] == "log1p(power / reference)"
    assert config["scipy_version"]


def test_validate_checkpoint_scaler_accepts_2d_and_rejects_1d_contract():
    stats = _stats()
    stats["preprocessing_config"] = preprocessing_config("2d")
    stats["scaler_id"] = scaler_id(stats)
    checkpoint = {
        "scaler_id": stats["scaler_id"],
        "preprocessing_config": preprocessing_config("2d"),
    }

    validate_checkpoint_scaler(checkpoint, stats, representation="2d")
    with pytest.raises(RuntimeError, match="otro preprocesamiento"):
        validate_checkpoint_scaler(checkpoint, stats)
