import numpy as np
import torch
from torch import nn

from src.compute_metrics import (
    measure_inference_pipeline_latency,
    measure_preprocessing_latency,
)


class _TinyModel(nn.Module):
    def forward(self, x):
        return x.mean(dim=tuple(range(1, x.ndim)), keepdim=False).unsqueeze(-1)


def test_preprocessing_latency_reports_per_window_statistics():
    windows = np.ones((2, 3, 8), dtype=np.float32)
    result = measure_preprocessing_latency(lambda x: x * 2, windows, warmup=0, reps=2)

    assert result["ms_per_window_mean"] >= 0
    assert result["ms_per_window_p95"] >= 0


def test_pipeline_latency_runs_transform_before_model_and_reports_rate():
    windows = np.ones((1, 3, 8), dtype=np.float32)
    calls = []

    def transform(x):
        calls.append(x.shape)
        return x * 2

    result = measure_inference_pipeline_latency(
        _TinyModel(), transform, windows, "cpu", warmup=0, reps=2,
    )

    assert calls == [windows.shape, windows.shape]
    assert result["ms_per_window_mean"] >= 0
    assert result["ms_per_window_p95"] >= 0
    assert result["seconds_per_hour_of_eeg"] >= 0
