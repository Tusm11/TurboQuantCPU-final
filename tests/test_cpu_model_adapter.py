import numpy as np
import pytest

torch = pytest.importorskip("torch")

from turboquant import TorchStateDictAdapter, TurboQuantCPU
from turboquant.evaluation import tree_nbytes


def test_state_dict_compression_round_trip():
    torch.manual_seed(7)
    engine = TurboQuantCPU(bits=2, dim=16, block_size=8, cache_adapter=TorchStateDictAdapter())
    model = torch.nn.Linear(16, 8, bias=True).cpu().eval()

    state_dict = model.state_dict()
    compressed = engine.compress_state_dict(state_dict)
    restored = engine.decompress_state_dict(compressed)

    assert tree_nbytes(compressed) < tree_nbytes(state_dict)
    assert set(restored.keys()) == set(state_dict.keys())
    for name, tensor in state_dict.items():
        restored_tensor = restored[name]
        assert restored_tensor.shape == tensor.shape
        assert torch.is_tensor(restored_tensor)


def test_compressed_state_can_be_loaded_back_into_model():
    torch.manual_seed(11)
    engine = TurboQuantCPU(bits=3, dim=16, block_size=8, cache_adapter=TorchStateDictAdapter())
    source_model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 8),
    ).cpu().eval()
    target_model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 8),
    ).cpu().eval()

    sample_input = torch.randn(4, 16)
    baseline_output = source_model(sample_input)

    compressed_state = engine.compress_module(source_model)
    engine.load_compressed_state(target_model, compressed_state)
    restored_output = target_model(sample_input)

    assert baseline_output.shape == restored_output.shape
    assert np.isfinite(restored_output.detach().cpu().numpy()).all()
    assert torch.mean((baseline_output - restored_output) ** 2).item() < 2.0
