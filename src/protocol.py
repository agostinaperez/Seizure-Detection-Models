"""Metadatos del protocolo experimental.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import scipy

from src.config import (
    FILTER_ORDER,
    FS,
    HIGH_FREQ,
    LOW_FREQ,
    OVERLAP,
    STRIDE_SAMPLES,
    STFT_BOUNDARY,
    STFT_DETREND,
    STFT_FMAX,
    STFT_FMIN,
    STFT_HOP,
    STFT_NPERSEG,
    STFT_PADDED,
    STFT_POWER_REFERENCE_V2,
    STFT_RETURN_ONESIDED,
    STFT_SCALING,
    STFT_WINDOW,
    WIN_SAMPLES,
    WIN_SECONDS_EFFECTIVE,
)


PROTOCOL_VERSION = 1
THRESHOLD_GRID = [round(i / 20, 2) for i in range(1, 20)]


def _digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def preprocessing_config(representation: str = "1d") -> dict[str, Any]:
    """Parámetros de representación que deben coincidir entre train y evaluación.

    Para ``representation="1d"`` devuelve el contrato histórico (señal cruda). Para
    ``representation="2d"`` agrega la representación STFT sin alterar el hash del brazo 1D,
    de modo que los checkpoints ya entrenados sigan siendo válidos.
    """
    base: dict[str, Any] = {
        "fs": FS,
        "win_samples": WIN_SAMPLES,
        "win_seconds_effective": WIN_SECONDS_EFFECTIVE,
        "overlap": OVERLAP,
        "stride_samples": STRIDE_SAMPLES,
        "low_freq": LOW_FREQ,
        "high_freq": HIGH_FREQ,
        "filter_order": FILTER_ORDER,
    }
    if representation == "2d":
        base = {**base, "representation": "stft", **stft_config()}
    return base


def split_config(split: dict) -> dict[str, Any]:
    """Extrae sólo la parte reproducible del split."""
    return {
        "protocol_version": split.get("protocol_version", PROTOCOL_VERSION),
        "train": list(split.get("train", [])),
        "val": list(split.get("val", [])),
        "test": list(split.get("test", [])),
        "test_ratio": split.get("test_ratio_solicitado"),
        "n_val_patients": split.get("n_val_patients_config"),
        "val_required_patients": list(split.get("val_required_patients", [])),
        "forced_train_patients": list(split.get("forced_train_patients", [])),
        "forced_test_patients": list(split.get("forced_test_patients", [])),
        "split_w_zsec": split.get("split_w_zsec"),
    }


def split_id(split: dict) -> str:
    """Hash estable de pacientes y parámetros del reparto."""
    return _digest(split_config(split))


def scaler_id(stats: dict) -> str:
    """Hash estable de los canales y estadísticas del RobustScaler."""
    payload = {
        "channels": list(stats.get("channels", [])),
        "median": np.asarray(stats["median"], dtype=np.float64).round(15).tolist(),
        "iqr": np.asarray(stats["iqr"], dtype=np.float64).round(15).tolist(),
    }
    return _digest(payload)


def compatibility_config(
    split: dict,
    scaler_stats: dict,
    *,
    model_config: dict[str, Any],
    event_config: dict[str, Any],
    max_false_alarms_per_hour: float,
    threshold_grid: list[float],
    seed: int,
    representation: str = "1d",
) -> dict[str, Any]:
    """Parte común que debe ser idéntica entre escenarios comparados."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split_id": split_id(split),
        "scaler_id": scaler_id(scaler_stats),
        "preprocessing": preprocessing_config(representation),
        "model_config": model_config,
        "event_config": event_config,
        "max_false_alarms_per_hour": float(max_false_alarms_per_hour),
        "threshold_grid": [float(t) for t in threshold_grid],
        "seed": int(seed),
    }


def validate_checkpoint_scaler(checkpoint: dict, scaler_stats: dict, representation: str = "1d") -> None:
    """Valida el contrato de preprocesamiento de un checkpoint formato 4."""
    required = ("scaler_id", "preprocessing_config")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise RuntimeError("Checkpoint incompleto: faltan " + ", ".join(missing))

    expected_preproc = preprocessing_config(representation)
    if not scaler_stats.get("split_id"):
        raise RuntimeError("El scaler embebido no contiene split_id.")
    if scaler_stats.get("scaler") != "robust":
        raise RuntimeError("El checkpoint no contiene estadísticas de RobustScaler.")
    if not scaler_stats.get("scaler_id"):
        raise RuntimeError("El scaler embebido no contiene scaler_id.")
    if scaler_stats.get("preprocessing_config") != expected_preproc:
        raise RuntimeError("El scaler embebido fue creado con otro preprocesamiento.")

    computed_id = scaler_id(scaler_stats)
    if scaler_stats["scaler_id"] != computed_id:
        raise RuntimeError("Las estadísticas del scaler embebidas están corruptas.")
    if checkpoint["scaler_id"] != computed_id:
        raise RuntimeError("El checkpoint y las estadísticas del scaler no coinciden.")
    if checkpoint["preprocessing_config"] != expected_preproc:
        raise RuntimeError("El checkpoint fue creado con otro preprocesamiento.")

def stft_config() -> dict[str, Any]:
    """Parámetros de la representación tiempo-frecuencia.

    Se agregan al contrato de preprocesamiento para que los checkpoints/escaladores 2D
    sean reproducibles e inconfundibles con los de la CNN-1D.
    """
    return {
        "stft_nperseg": STFT_NPERSEG,
        "stft_noverlap": STFT_NPERSEG - STFT_HOP,
        "stft_hop": STFT_HOP,
        "stft_window": STFT_WINDOW,
        "stft_fmin": STFT_FMIN,
        "stft_fmax": STFT_FMAX,
        "stft_nfft": STFT_NPERSEG,
        "stft_scaling": STFT_SCALING,
        "stft_detrend": STFT_DETREND,
        "stft_return_onesided": STFT_RETURN_ONESIDED,
        "stft_boundary": STFT_BOUNDARY,
        "stft_padded": STFT_PADDED,
        "stft_axis": -1,
        "stft_quantity": "power_spectrum",
        "stft_power_reference_v2": STFT_POWER_REFERENCE_V2,
        "stft_power_reference_units": "V^2",
        "stft_transform": "log1p(power / reference)",
        "scipy_version": scipy.__version__,
    }