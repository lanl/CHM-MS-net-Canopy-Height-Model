"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

"""
Exponential Moving Average for Model Parameters.

This module implements parameter-only EMA with TensorFlow-style warmup.
The warmup schedule prevents the EMA from being dominated by random 
initialization weights early in training.
"""

import copy
import torch
import torch.nn as nn


class EMA:
    """
    Exponential Moving Average with warmup.
    
    Maintains a moving average of model parameters using the schedule:
        d_n = min(decay, (1 + n) / (10 + n))
    where n is the number of updates. This provides a gradual warmup
    that stabilizes the EMA during early training.
    
    Parameters
    ----------
    model : nn.Module
        Model to track (will be deep copied)
    decay : float
        Target decay rate (default: 0.999)
    warmup : bool
        Whether to use warmup schedule (default: True)
    
    Attributes
    ----------
    module : nn.Module
        EMA model (kept in eval mode with requires_grad=False)
    decay : float
        Target decay rate
    warmup : bool
        Whether warmup is enabled
    num_updates : int
        Number of EMA updates performed
    """
    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """
        Update EMA parameters from current model.
        
        Parameters
        ----------
        model : nn.Module
            Current model (source of parameters)
        """
        self.num_updates += 1
        n = self.num_updates
        d = min(self.decay, (1 + n) / (10 + n)) if self.warmup else self.decay
        
        for e, p in zip(self.module.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1.0 - d)
        
        # Copy buffers (none with GroupNorm, but kept for completeness)
        for eb, mb in zip(self.module.buffers(), model.buffers()):
            eb.copy_(mb)

    def state_dict(self):
        """Return state dict including EMA module and update counter."""
        return {
            "module": self.module.state_dict(),
            "num_updates": self.num_updates,
            "decay": self.decay,
            "warmup": self.warmup
        }

    def load_state_dict(self, sd):
        """Load state dict."""
        self.module.load_state_dict(sd["module"])
        self.num_updates = sd["num_updates"]
        self.decay = sd["decay"]
        self.warmup = sd["warmup"]
