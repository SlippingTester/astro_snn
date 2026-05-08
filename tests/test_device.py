import pytest
import torch
from utils.device import resolve_device


def test_resolve_cpu():
    assert resolve_device('cpu') == torch.device('cpu')


def test_resolve_auto_falls_back_to_cpu_when_no_cuda():
    if not torch.cuda.is_available():
        assert resolve_device('auto') == torch.device('cpu')
    else:
        assert resolve_device('auto') == torch.device('cuda:0')


@pytest.mark.skipif(torch.cuda.is_available(), reason="requires no CUDA")
def test_resolve_cuda_raises_without_gpu():
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device('cuda')


def test_resolve_invalid_spec_raises():
    with pytest.raises(ValueError):
        resolve_device('mps')
    with pytest.raises(ValueError):
        resolve_device('')
