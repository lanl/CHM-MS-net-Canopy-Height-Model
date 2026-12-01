#!/usr/bin/env python3
"""Quick test of U-Net Lightning module."""
import sys
sys.path.insert(0, '.')

from u_net.unet_lightning import U_Net
import torch

print("Testing U-Net Lightning Module...")

# Test 1: Module creation
model = U_Net(
    net_name='TestUNet',
    in_channels=68,
    out_channels=1,
    lr=1e-4
)
print(f"✓ U_Net module created")
print(f"✓ Parameter count: {model.num_params()/1e6:.2f}M")

# Test 2: Forward pass with multi-scale input (like DataLoader provides)
x_list = [
    torch.randn(2, 68, 27, 27),   # Coarsest
    torch.randn(2, 68, 54, 54),
    torch.randn(2, 68, 108, 108),
    torch.randn(2, 68, 216, 216),
    torch.randn(2, 68, 432, 432),  # Finest
]
masks = None

out = model(x_list, masks)
assert out.shape == (2, 1, 432, 432), f"Wrong shape: {out.shape}"
print(f"✓ Forward pass works with multi-scale input: {out.shape}")

# Test 3: EMA initialization
model.ema = None
model.training = True
model.on_train_batch_end(None, None, 0)
assert model.ema is not None, "EMA not initialized"
print(f"✓ EMA initializes correctly")

# Test 4: Flexible input channels
model4 = U_Net(in_channels=4, out_channels=1)
x4_list = [torch.randn(1, 4, 432, 432)]
out4 = model4(x4_list)
assert out4.shape == (1, 1, 432, 432)
print(f"✓ Flexible input channels work (4 channels)")

print("\n✓✓✓ All U-Net Lightning tests passed!")
