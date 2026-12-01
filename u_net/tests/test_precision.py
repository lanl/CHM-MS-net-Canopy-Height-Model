"""
Precision Selection Tests.

Verifies that precision selection works correctly for different hardware.
"""

import pytest
import torch
from u_net.training.precision import select_precision, PrecisionConfig


def test_precision_config_creation():
    """Test that PrecisionConfig can be created."""
    config = PrecisionConfig("cuda", torch.bfloat16, False)
    assert config.device_type == "cuda"
    assert config.amp_dtype == torch.bfloat16
    assert config.use_grad_scaler is False


def test_cpu_selects_fp32():
    """Test that CPU device selects FP32."""
    device = torch.device("cpu")
    config = select_precision(device)
    
    assert config.device_type == "cpu"
    assert config.amp_dtype is None
    assert config.use_grad_scaler is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_selects_precision():
    """Test that CUDA device selects appropriate precision."""
    device = torch.device("cuda:0")
    config = select_precision(device)
    
    assert config.device_type == "cuda"
    # Should select either bf16 or fp16 depending on hardware
    assert config.amp_dtype in [torch.bfloat16, torch.float16]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bf16_requires_no_scaler():
    """Test that BF16 mode doesn't use gradient scaler."""
    device = torch.device("cuda:0")
    config = select_precision(device, prefer="bf16")
    
    if config.amp_dtype == torch.bfloat16:
        assert config.use_grad_scaler is False, \
            "BF16 should not use gradient scaler"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_fp16_requires_scaler():
    """Test that FP16 mode uses gradient scaler."""
    device = torch.device("cuda:0")
    
    # Try to force fp16
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8 or not torch.cuda.is_bf16_supported():
        # GPU doesn't support bf16, should fall back to fp16
        config = select_precision(device, prefer="bf16")
        if config.amp_dtype == torch.float16:
            assert config.use_grad_scaler is True, \
                "FP16 should use gradient scaler"


def test_fp32_preference():
    """Test that FP32 can be explicitly requested."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    
    config = select_precision(device, prefer="fp32")
    
    assert config.amp_dtype is None
    assert config.use_grad_scaler is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_precision_config_usable_with_autocast():
    """Test that precision config works with torch.autocast."""
    device = torch.device("cuda:0")
    config = select_precision(device)
    
    x = torch.randn(2, 3, 4, 4, device=device)
    
    # Should not raise error
    with torch.autocast(
        device_type=config.device_type,
        dtype=config.amp_dtype,
        enabled=config.amp_dtype is not None
    ):
        y = x * 2
    
    assert y.shape == x.shape
