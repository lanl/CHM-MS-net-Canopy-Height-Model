from __future__ import annotations

"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

"""
Mixed Precision Selection for Training.

Automatically detects hardware capabilities and selects appropriate
precision mode: bfloat16 (best) > float16 (good) > float32 (safe fallback).
"""

from dataclasses import dataclass
from typing import Optional
import torch


@dataclass(frozen=True)
class PrecisionConfig:
    """
    Precision configuration for training.
    
    Attributes
    ----------
    device_type : str
        Device type (cuda, cpu, etc.)
    amp_dtype : Optional[torch.dtype]
        Autocast dtype (bfloat16, float16, or None for fp32)
    use_grad_scaler : bool
        Whether to use GradScaler (True for fp16, False for bf16/fp32)
    """
    device_type: str
    amp_dtype: Optional[torch.dtype]
    use_grad_scaler: bool


def select_precision(device: torch.device, prefer: str = "bf16") -> PrecisionConfig:
    """
    Select optimal precision based on hardware capabilities.
    
    Fallback hierarchy:
    1. BF16 (best) - Ampere/Ada/Hopper GPUs (RTX 30xx+, A100, H100)
    2. FP16 (good) - Older GPUs (RTX 20xx, V100, etc.)
    3. FP32 (safe) - CPU or very old hardware
    
    Parameters
    ----------
    device : torch.device
        Target device
    prefer : str
        Preferred precision mode: 'bf16', 'fp16', or 'fp32' (default: 'bf16')
    
    Returns
    -------
    PrecisionConfig
        Configuration with device_type, amp_dtype, and grad scaler flag
    
    Examples
    --------
    >>> device = torch.device('cuda:0')
    >>> prec = select_precision(device)
    >>> # Use in training:
    >>> scaler = torch.amp.GradScaler('cuda', enabled=prec.use_grad_scaler)
    >>> with torch.autocast(prec.device_type, dtype=prec.amp_dtype, enabled=prec.amp_dtype is not None):
    >>>     loss = model(x)
    """
    if device.type != "cuda" or prefer == "fp32":
        return PrecisionConfig(device.type, None, False)
    
    major, _ = torch.cuda.get_device_capability(device)
    
    if prefer == "bf16" and major >= 8 and torch.cuda.is_bf16_supported():
        return PrecisionConfig("cuda", torch.bfloat16, False)
    
    return PrecisionConfig("cuda", torch.float16, True)
