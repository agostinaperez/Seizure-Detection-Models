import torch

from src.compute_metrics import count_parameters
from src.config import CONV2D_KERNELS, CONV_CHANNELS, FC_UNITS, N_CHANNELS
from src.evaluate import load_checkpoint, rebuild_model
from src.model import SeizureCNN2D
from src.preprocessing import spectrogram_shape


def _input(batch: int = 2):
    return torch.randn(batch, N_CHANNELS, *spectrogram_shape())


def test_forward_shape():
    model = SeizureCNN2D()
    model.eval()
    x = _input()
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1)


def test_parameter_count():
    model = SeizureCNN2D()
    info = count_parameters(model)
    assert info["n_params_total"] == 2217025


def test_pool21_preserves_temporal_axis():
    model = SeizureCNN2D()
    model.eval()
    x = _input(1)
    with torch.no_grad():
        conv_out = model.conv(x)
    # frecuencia colapsa a 1, el eje temporal queda en 9 (no se pierde resolución).
    assert conv_out.shape == (1, CONV_CHANNELS[-1], 1, 9)


def test_predict_proba_matches_sigmoid_and_in_range():
    model = SeizureCNN2D()
    model.eval()
    x = _input(1)
    with torch.no_grad():
        logits = model(x)
        proba = model.predict_proba(x)
    assert proba.shape == (1, 1)
    assert bool((proba >= 0).all() and (proba <= 1).all())
    torch.testing.assert_close(proba, torch.sigmoid(logits))


def test_forward_depends_on_input():
    torch.manual_seed(123)
    model = SeizureCNN2D().eval()
    zeros = torch.zeros(1, N_CHANNELS, *spectrogram_shape())
    spectrogram = torch.randn(1, N_CHANNELS, *spectrogram_shape())
    with torch.no_grad():
        zero_logits = model(zeros)
        signal_logits = model(spectrogram)
    assert not torch.allclose(zero_logits, signal_logits)


def test_checkpoint_roundtrip(tmp_path):
    model = SeizureCNN2D()
    model.eval()
    checkpoint = {
        "model_config": {
            "arch": "2d",
            "in_channels": N_CHANNELS,
            "conv_channels": list(CONV_CHANNELS),
            "conv_kernels": list(CONV2D_KERNELS),
            "fc_units": FC_UNITS,
            "dropout": 0.4,
        },
        "model_state_dict": model.state_dict(),
    }
    path = tmp_path / "model2d.pt"
    torch.save(checkpoint, path)

    loaded = load_checkpoint(path)
    rebuilt = rebuild_model(loaded)
    rebuilt.eval()

    x = _input(1)
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x))
