"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

"""
Loss functions for U-Net training.

Simple MSE loss wrapper for consistency with MS-Net.
"""

import torch
import torch.nn.functional as F


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean Squared Error loss in FP32.
    
    Parameters
    ----------
    pred : torch.Tensor
        Predicted values (any dtype)
    target : torch.Tensor
        Ground truth values (any dtype)
    
    Returns
    -------
    torch.Tensor
        MSE loss in FP32
    """
    return F.mse_loss(pred.float(), target.float())
