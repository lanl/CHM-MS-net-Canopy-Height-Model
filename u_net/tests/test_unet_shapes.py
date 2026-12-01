"""
U-Net Shape Tests.

Verifies that U-Net produces correct output shapes and skip connection shapes.
"""

import pytest
import torch
from u_net.models.unet import UNet


@pytest.fixture
def model():
    """Create a U-Net model for testing."""
    torch.manual_seed(0)
    return UNet(in_channels=68, out_channels=1).eval()


@pytest.fixture
def x():
    """Create input tensor."""
    torch.manual_seed(1)
    return torch.randn(1, 68, 432, 432)


def test_output_shape(model, x):
    """Test that output has correct shape."""
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 432, 432), f"Expected (1,1,432,432), got {out.shape}"


def test_skip_shapes(model, x):
    """Test that skip connections have correct shapes."""
    with torch.no_grad():
        out, skips = model(x, return_skips=True)
    
    expected = [(32, 432), (64, 216), (128, 108), (256, 54)]
    assert len(skips) == 4, f"Expected 4 skips, got {len(skips)}"
    
    for i, (s, (c, hw)) in enumerate(zip(skips, expected)):
        assert tuple(s.shape) == (1, c, hw, hw), \
            f"Skip {i}: expected (1,{c},{hw},{hw}), got {tuple(s.shape)}"


def test_divisibility_guard(model):
    """Test that non-divisible inputs raise ValueError."""
    with pytest.raises(ValueError, match="must be divisible by"):
        model(torch.randn(1, 68, 433, 433))


def test_different_input_channels():
    """Test that model works with different input channel counts."""
    # Test with 4 channels (base model without AE)
    model4 = UNet(in_channels=4, out_channels=1).eval()
    x4 = torch.randn(1, 4, 432, 432)
    out4 = model4(x4)
    assert out4.shape == (1, 1, 432, 432)
    
    # Test with 68 channels (base + 64-channel AE)
    model68 = UNet(in_channels=68, out_channels=1).eval()
    x68 = torch.randn(1, 68, 432, 432)
    out68 = model68(x68)
    assert out68.shape == (1, 1, 432, 432)


def test_batch_size():
    """Test that model works with different batch sizes."""
    model = UNet(in_channels=68, out_channels=1).eval()
    
    for batch_size in [1, 2, 4, 8]:
        x = torch.randn(batch_size, 68, 432, 432)
        out = model(x)
        assert out.shape == (batch_size, 1, 432, 432), \
            f"Batch size {batch_size}: expected shape ({batch_size},1,432,432), got {out.shape}"
