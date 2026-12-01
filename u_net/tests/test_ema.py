"""
EMA Tests.

Verifies that the Exponential Moving Average implementation works correctly.
"""

import pytest
import torch
import torch.nn as nn
from u_net.training.ema import EMA


class SimpleModel(nn.Module):
    """Simple model for testing EMA."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 1)


def test_ema_initialization():
    """Test that EMA initializes correctly."""
    model = SimpleModel()
    ema = EMA(model, decay=0.999, warmup=True)
    
    assert ema.num_updates == 0
    assert ema.decay == 0.999
    assert ema.warmup is True
    
    # Check that EMA module is in eval mode
    assert not ema.module.training
    
    # Check that EMA parameters don't require gradients
    for p in ema.module.parameters():
        assert not p.requires_grad


def test_ema_first_update():
    """Test that first EMA update uses warmup schedule."""
    torch.manual_seed(42)
    model = SimpleModel()
    
    # Get initial parameter value
    init_weight = model.fc.weight.data.clone()
    
    # Create EMA
    ema = EMA(model, decay=0.999, warmup=True)
    
    # Modify model parameters
    with torch.no_grad():
        model.fc.weight.data.fill_(1.0)
    
    # First update: d_1 = min(0.999, (1+1)/(10+1)) = 2/11 ≈ 0.182
    ema.update(model)
    
    expected_decay = min(0.999, 2.0 / 11.0)
    expected = init_weight * expected_decay + 1.0 * (1 - expected_decay)
    
    assert torch.allclose(ema.module.fc.weight.data, expected, atol=1e-6), \
        "First EMA update does not match expected warmup value"


def test_ema_multiple_updates():
    """Test that EMA converges correctly over multiple updates."""
    torch.manual_seed(42)
    model = SimpleModel()
    ema = EMA(model, decay=0.9, warmup=False)
    
    # Update several times with model weights = 1.0
    with torch.no_grad():
        model.fc.weight.data.fill_(1.0)
    
    for _ in range(10):
        ema.update(model)
    
    # EMA should approach 1.0 (but not exactly due to decay)
    # After 10 updates with decay=0.9: EMA ≈ 1 - 0.9^10 ≈ 0.651
    expected_value = 1.0 - 0.9**10
    
    assert ema.module.fc.weight.data.mean() > expected_value * 0.9, \
        "EMA not converging correctly"


def test_ema_no_warmup():
    """Test EMA without warmup uses constant decay."""
    torch.manual_seed(42)
    model = SimpleModel()
    ema = EMA(model, decay=0.9, warmup=False)
    
    init_weight = ema.module.fc.weight.data.clone()
    
    with torch.no_grad():
        model.fc.weight.data.fill_(1.0)
    
    ema.update(model)
    
    # Should use constant decay of 0.9
    expected = init_weight * 0.9 + 1.0 * 0.1
    
    assert torch.allclose(ema.module.fc.weight.data, expected, atol=1e-6), \
        "EMA without warmup not using constant decay"


def test_ema_state_dict():
    """Test that EMA state dict can be saved and loaded."""
    torch.manual_seed(42)
    model = SimpleModel()
    ema1 = EMA(model, decay=0.999, warmup=True)
    
    # Perform some updates
    for _ in range(5):
        ema1.update(model)
    
    # Save state dict
    state = ema1.state_dict()
    
    # Create new EMA and load state
    model2 = SimpleModel()
    ema2 = EMA(model2, decay=0.5, warmup=False)  # Different initial config
    ema2.load_state_dict(state)
    
    # Check that all state is restored
    assert ema2.num_updates == 5
    assert ema2.decay == 0.999
    assert ema2.warmup is True
    assert torch.equal(ema1.module.fc.weight, ema2.module.fc.weight)


def test_ema_requires_grad():
    """Test that EMA parameters never require gradients."""
    model = SimpleModel()
    ema = EMA(model, decay=0.999)
    
    # Update multiple times
    for _ in range(10):
        ema.update(model)
    
    # Verify no gradients
    for p in ema.module.parameters():
        assert not p.requires_grad
        assert p.grad is None
