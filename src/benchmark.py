"""
Comparación de cómputo CNN-1D vs CNN-2D SIN entrenar ni tocar el dataset.

    python -m src.benchmark --device cuda
    python -m src.benchmark --device cpu

Motivación
----------
El CV mide las métricas clínicas (sensibilidad, FA/h, latencia de detección...), pero no
deja una comparación de COSTO COMPUTACIONAL lado a lado de los dos brazos. Este módulo la
arma en una sola corrida, en segundos, sobre datos SINTÉTICOS (no usa el CHB-MIT), así que
no hace falta reentrenar nada. Está pensado para correr en Colab en la misma sesión/máquina
que el CV del brazo 2D, así los números de latencia de ambos brazos son comparables.

Qué se mide (por brazo)
-----------------------
- Parámetros: total, entrenables y desglose conv/fc/other. Independiente del hardware.
- MACs / FLOPs por ventana (torchinfo). Independiente del hardware.
- Latencia de INFERENCIA del modelo solo (ms/ventana + segundos por hora de EEG).
- Latencia de REPRESENTACIÓN (transformación de entrada: escalado en 1D, STFT+escalado en
  2D), medida en CPU porque stft_log_power/apply_scaler son scipy/numpy.
- Latencia de PIPELINE = representación + forward del modelo (copia a device incluida).

Dónde corre cada cosa
---------------------
La REPRESENTACIÓN (stft_log_power y apply_scaler) corre SIEMPRE en CPU: son funciones
scipy/numpy, no PyTorch. El MODELO corre en el device pedido (cuda o cpu). Por eso la
latencia de pipeline refleja: CPU (transform) + copia host->device + GPU/CPU (forward).
Este desglose es el punto central de la comparación: el brazo 2D agrega el costo de la STFT
sobre el brazo 1D, y el brazo 2D también tiene ~2.5x más parámetros que el 1D.

El scaler_stats es sintético (median=0, iqr=1): el costo de apply_scaler no depende de los
valores de las stats, solo de la forma del array, así que el timing es fiel.

Salida
------
Imprime una tabla comparativa y guarda un JSON con el detalle completo en
`results/benchmark.json` (se pisa en cada corrida; es la comparación completa de ambos
brazos, no un histórico).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.compute_metrics import (
    count_parameters,
    measure_flops,
    measure_inference_latency,
    measure_inference_pipeline_latency,
    measure_preprocessing_latency,
)
from src.config import BASE_DIR, N_CHANNELS, SEED, WIN_SAMPLES
from src.model import SeizureCNN, SeizureCNN2D
from src.preprocessing import VALID_CHANNELS, apply_scaler, spectrogram_shape, stft_log_power

# Salida por defecto. Se pisa en cada corrida (contiene la comparación completa de ambos
# brazos, no un histórico acumulado).
BENCHMARK_OUT = BASE_DIR / "results" / "benchmark.json"


def _resolve_device(requested: str | None) -> str:
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _dummy_scaler_stats() -> dict:
    """Stats sintéticas válidas para apply_scaler. Los valores no afectan el timing."""
    n = len(VALID_CHANNELS)
    return {
        "channels": list(VALID_CHANNELS),
        "median": np.zeros(n, dtype=np.float32),
        "iqr": np.ones(n, dtype=np.float32),
    }


def _benchmark_arm(model: torch.nn.Module, transform, input_shape: tuple[int, ...],
                   sample_windows: np.ndarray, device: str) -> dict:
    """Mide todas las métricas de cómputo de UN brazo (1d o 2d)."""
    # Independientes del hardware.
    params = count_parameters(model)
    flops = measure_flops(model, input_shape)

    # Dependientes del hardware. La representación corre en CPU (scipy/numpy).
    representation = measure_preprocessing_latency(transform, sample_windows)

    model_input = transform(sample_windows)
    sample_input = torch.from_numpy(np.ascontiguousarray(model_input)).to(device)
    inference = measure_inference_latency(model, sample_input, device)

    pipeline = measure_inference_pipeline_latency(model, transform, sample_windows, device)

    return {
        "input_shape": list(input_shape),
        "n_params_total": params["n_params_total"],
        "n_params_trainable": params["n_params_trainable"],
        "params_by_block": params["params_by_block"],
        "macs_per_window": flops["macs_per_window"],
        "flops_per_window": flops["flops_per_window"],
        "inference_ms_per_window_mean": inference["ms_per_window_mean"],
        "inference_ms_per_window_p95": inference["ms_per_window_p95"],
        "inference_seconds_per_hour_of_eeg": inference["seconds_per_hour_of_eeg"],
        "representation_preprocessing_ms_per_window_mean": representation["ms_per_window_mean"],
        "representation_preprocessing_ms_per_window_p95": representation["ms_per_window_p95"],
        "pipeline_ms_per_window_mean": pipeline["ms_per_window_mean"],
        "pipeline_ms_per_window_p95": pipeline["ms_per_window_p95"],
        "pipeline_seconds_per_hour_of_eeg": pipeline["seconds_per_hour_of_eeg"],
    }


def _run(device: str, out: Path) -> dict:
    # Misma muestra sintética para ambos brazos: así la comparación es justa (misma entrada,
    # distinta representación y distinto modelo).
    sample_windows = np.random.default_rng(SEED).normal(
        0.0, 1e-5, size=(1, N_CHANNELS, WIN_SAMPLES),
    ).astype(np.float32)
    stats = _dummy_scaler_stats()

    # Cada brazo: modelo (en el device) + transform de representación (CPU) + shape de entrada.
    arms: dict[str, tuple[torch.nn.Module, object, tuple[int, ...]]] = {
        "1d": (
            SeizureCNN().to(device),
            lambda windows: apply_scaler(windows, stats),
            (1, N_CHANNELS, WIN_SAMPLES),
        ),
        "2d": (
            SeizureCNN2D().to(device),
            lambda windows: apply_scaler(stft_log_power(windows), stats),
            (1, N_CHANNELS, *spectrogram_shape()),
        ),
    }

    results: dict[str, dict] = {}
    for name, (model, transform, input_shape) in arms.items():
        results[name] = _benchmark_arm(model, transform, input_shape, sample_windows, device)

    payload = {
        "meta": {
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda if device == "cuda" else None,
            "sample_shape": [1, N_CHANNELS, WIN_SAMPLES],
            "sample_seed": SEED,
            "note": (
                "representación (STFT/escalado) en CPU (scipy/numpy); modelo en el device "
                "indicado. Medición sobre datos sintéticos; no requiere el dataset."
            ),
        },
        "1d": results["1d"],
        "2d": results["2d"],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    return payload


def _print_table(payload: dict) -> None:
    r1, r2 = payload["1d"], payload["2d"]

    def ms(v: float) -> str:
        return f"{v:.3f} ms"

    def spm(v: float) -> str:
        return f"{v:.2f} s"

    rows = [
        ("Parámetros totales", f"{r1['n_params_total']:,}", f"{r2['n_params_total']:,}"),
        ("  conv / fc / other", str(r1["params_by_block"]), str(r2["params_by_block"])),
        ("FLOPs por ventana", f"{r1['flops_per_window'] / 1e6:.1f} M", f"{r2['flops_per_window'] / 1e6:.1f} M"),
        ("MACs por ventana", f"{r1['macs_per_window'] / 1e6:.1f} M", f"{r2['macs_per_window'] / 1e6:.1f} M"),
        ("Repr. (CPU) ms/ventana", ms(r1['representation_preprocessing_ms_per_window_mean']), ms(r2['representation_preprocessing_ms_per_window_mean'])),
        ("Inferencia (modelo) ms/ventana", ms(r1['inference_ms_per_window_mean']), ms(r2['inference_ms_per_window_mean'])),
        ("Pipeline (repr+modelo) ms/ventana", ms(r1['pipeline_ms_per_window_mean']), ms(r2['pipeline_ms_per_window_mean'])),
        ("Pipeline: s por hora de EEG", spm(r1['pipeline_seconds_per_hour_of_eeg']), spm(r2['pipeline_seconds_per_hour_of_eeg'])),
    ]

    print("\n" + "=" * 78)
    print(f"BENCHMARK CNN-1D vs CNN-2D  (device={payload['meta']['device']}, "
          f"gpu={payload['meta']['gpu_name'] or 'n/a'})")
    print("=" * 78)
    print(f"{'métrica':<32}{'1d':>22}{'2d':>22}")
    print("-" * 78)
    for label, a, b in rows:
        print(f"{label:<32}{a:>22}{b:>22}")
    print("=" * 78)
    print("La representación (STFT/escalado) corre en CPU; el modelo en el device indicado.")
    print("Un pipeline < 3600 s/hora de EEG corre en tiempo real.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Comparación de cómputo CNN-1D vs CNN-2D (sin dataset, datos sintéticos).",
    )
    parser.add_argument("--device", type=str, default=None, help="'cuda' o 'cpu' (default: auto).")
    parser.add_argument("--out", type=str, default=str(BENCHMARK_OUT),
                        help="Ruta del JSON de salida.")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    out = Path(args.out)
    payload = _run(device, out)
    _print_table(payload)
    print(f"\nDetalle guardado en: {out}")


if __name__ == "__main__":
    main()
