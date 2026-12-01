"""
U-Net Skip Connection Tests.

Verifies that skip connections are wired correctly and carry information.
"""

import pytest
import torch
from u_net.models.unet import UNet


@pytest.fixture(scope="module")
def model():
    """Create a U-Net model for testing."""
    torch.manual_seed(0)
    return UNet(in_channels=68, out_channels=1).eval()


@pytest.fixture(scope="module")
def x():
    """Create input tensor."""
    torch.manual_seed(1)
    return torch.randn(1, 68, 432, 432)


def test_skip_wiring_identical(model, x):
    """Test that skip connections are bit-identical from encoder to decoder."""
    enc_out, up_in, hooks = {}, {}, []
    
    # Register hooks on encoder outputs
    encoders = [model.stem] + list(model.enc_blocks)[:-1]
    for lvl, m in enumerate(encoders):
        hooks.append(m.register_forward_hook(
            lambda mod, inp, out, lvl=lvl: enc_out.__setitem__(lvl, out.detach().clone())))
    
    # Register hooks on decoder skip inputs
    for j, up in enumerate(model.ups):
        lvl = model.depth - 1 - j
        hooks.append(up.register_forward_pre_hook(
            lambda mod, args, lvl=lvl: up_in.__setitem__(lvl, args[1].detach().clone())))
    
    # Run forward pass
    with torch.no_grad():
        model(x)
    
    # Remove hooks
    for h in hooks:
        h.remove()
    
    # Verify bit-identical
    for lvl in range(model.depth):
        assert torch.equal(enc_out[lvl], up_in[lvl]), \
            f"Skip wiring broken at level {lvl}"


def test_decoder_input_channels(model):
    """Test that decoder blocks have correct input channel counts."""
    expected = [512, 256, 128, 64]  # up_out + skip_ch
    actual = [u.block[0].in_channels for u in model.ups]
    assert actual == expected, \
        f"Decoder input channels mismatch: expected {expected}, got {actual}"


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_each_skip_matters(model, x, level):
    """Test that zeroing each skip connection changes the output."""
    with torch.no_grad():
        ref = model(x)
        abl = model(x, drop_skips=(level,))
    
    rel_change = (ref - abl).abs().mean() / (ref.abs().mean() + 1e-12)
    assert rel_change > 1e-3, \
        f"Output insensitive to skip level {level} (relative change: {rel_change:.6f})"


def test_skip_slices_receive_gradients(x):
    """Test that skip channels receive gradients during backprop."""
    model = UNet(in_channels=68, out_channels=1).train()
    model(x).square().mean().backward()
    
    for j, up in enumerate(model.ups):
        skip_ch = model.scales[model.depth - 1 - j]
        g = up.block[0].weight.grad
        
        # Check skip channels have gradients
        assert g[:, :skip_ch].abs().sum() > 0, \
            f"No gradient into skip channels of up[{j}]"
        
        # Check upsampled channels have gradients
        assert g[:, skip_ch:].abs().sum() > 0, \
            f"No gradient into upsampled channels of up[{j}]"


def test_all_skips_matter(model, x):
    """Test that zeroing all skips significantly changes output."""
    with torch.no_grad():
        ref = model(x)
        abl = model(x, drop_skips=(0, 1, 2, 3))
    
    rel_change = (ref - abl).abs().mean() / (ref.abs().mean() + 1e-12)
    assert rel_change > 0.01, \
        f"Output insensitive to all skips (relative change: {rel_change:.6f})"
