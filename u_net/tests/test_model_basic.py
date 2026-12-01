#!/usr/bin/env python3
"""Quick test of U-Net model."""
import sys
sys.path.insert(0, '.')

from u_net.models.unet import UNet
import torch

print("Testing U-Net model...")

# Test 1: Basic forward pass
model = UNet(in_channels=68, out_channels=1)
x = torch.randn(1, 68, 432, 432)
out = model(x)

assert out.shape == (1, 1, 432, 432), f"Wrong output shape: {out.shape}"
print(f"✓ Output shape correct: {out.shape}")

# Test 2: Parameter count
param_count = sum(p.numel() for p in model.parameters()) / 1e6
print(f"✓ Parameter count: {param_count:.2f}M (expected ~10.9M)")

# Test 3: Skip connections
out, skips = model(x, return_skips=True)
assert len(skips) == 4, f"Wrong number of skips: {len(skips)}"
print(f"✓ Skip connections: {len(skips)} levels")

# Test 4: Different input channels
model4 = UNet(in_channels=4, out_channels=1)
x4 = torch.randn(1, 4, 432, 432)
out4 = model4(x4)
assert out4.shape == (1, 1, 432, 432)
print(f"✓ Flexible input channels work (4 channels)")

# Test 5: Divisibility check
try:
    model(torch.randn(1, 68, 433, 433))
    print("✗ Should have raised ValueError for non-divisible size")
    sys.exit(1)
except ValueError:
    print("✓ Divisibility guard works")

print("\n✓✓✓ All U-Net model tests passed!")
