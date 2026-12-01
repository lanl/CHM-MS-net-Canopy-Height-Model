from __future__ import annotations

"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

"""
U-Net Architecture for CHM Prediction.

This module implements a 2D U-Net with the following specifications:
- Input: (B, in_channels, 432, 432)
- Output: (B, out_channels, 432, 432)
- Architecture: 32→64→128→256→512→256→128→64→32 channels
- Downsampling: Strided conv (k=3, s=2, pad=1)
- Upsampling: ConvTranspose2d (k=2, s=2)
- Normalization: GroupNorm(8)
- Activation: SiLU
- Skip connections: Concatenation at every resolution level
"""

from typing import Iterable, Sequence
import torch
import torch.nn as nn


def conv_block(in_ch: int, out_ch: int, groups: int = 8) -> nn.Sequential:
    """
    Double convolution block: 2 x (Conv3x3 -> GroupNorm -> SiLU).
    
    Parameters
    ----------
    in_ch : int
        Number of input channels
    out_ch : int
        Number of output channels
    groups : int
        Number of groups for GroupNorm (default: 8)
    
    Returns
    -------
    nn.Sequential
        Sequential module with conv-norm-activation pattern
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_ch),
        nn.SiLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_ch),
        nn.SiLU(),
    )


class Down(nn.Module):
    """
    Strided-conv downsampling block (replaces pooling).
    
    Downsamples by factor of 2 using strided convolution and changes channel count.
    
    Parameters
    ----------
    in_ch : int
        Number of input channels
    out_ch : int
        Number of output channels
    groups : int
        Number of groups for GroupNorm (default: 8)
    """
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Up(nn.Module):
    """
    Upsampling block with skip connection.
    
    Uses ConvTranspose2d for 2x upsampling, concatenates skip connection,
    then applies conv_block.
    
    Parameters
    ----------
    in_ch : int
        Number of input channels (from previous layer)
    skip_ch : int
        Number of channels in skip connection
    out_ch : int
        Number of output channels
    groups : int
        Number of groups for GroupNorm (default: 8)
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.block = conv_block(out_ch + skip_ch, out_ch, groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with skip connection.
        
        Parameters
        ----------
        x : torch.Tensor
            Input from previous layer (lower resolution)
        skip : torch.Tensor
            Skip connection from encoder (same resolution as upsampled x)
        
        Returns
        -------
        torch.Tensor
            Processed features after upsampling and skip concatenation
        """
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            raise RuntimeError(
                f"Skip/upsample size mismatch: {tuple(x.shape)} vs {tuple(skip.shape)}"
            )
        return self.block(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """
    U-Net architecture for CHM prediction.
    
    Implements a standard U-Net with:
    - 4 downsampling stages (432 → 216 → 108 → 54 → 27)
    - Bottleneck at 27x27 resolution
    - 4 upsampling stages back to 432x432
    - Skip connections at every resolution
    
    Parameters
    ----------
    in_channels : int
        Number of input channels (default: 68 for wvimg+solar+sensor+dem+ae)
    out_channels : int
        Number of output channels (default: 1 for CHM)
    scales : Sequence[int]
        Channel counts at each scale (default: (32, 64, 128, 256, 512))
    groups : int
        Number of groups for GroupNorm (default: 8)
    """
    def __init__(
        self,
        in_channels: int = 68,
        out_channels: int = 1,
        scales: Sequence[int] = (32, 64, 128, 256, 512),
        groups: int = 8
    ):
        super().__init__()
        self.scales = tuple(scales)
        self.depth = len(self.scales) - 1
        s = self.scales
        
        # Encoder
        self.stem = conv_block(in_channels, s[0], groups)
        self.downs = nn.ModuleList([
            Down(s[i], s[i + 1], groups) for i in range(self.depth)
        ])
        self.enc_blocks = nn.ModuleList([
            conv_block(s[i + 1], s[i + 1], groups) for i in range(self.depth)
        ])
        
        # Decoder
        self.ups = nn.ModuleList([
            Up(s[i + 1], s[i], s[i], groups) 
            for i in reversed(range(self.depth))
        ])
        
        # Output head
        self.head = nn.Conv2d(s[0], out_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        return_skips: bool = False,
        drop_skips: Iterable[int] = ()
    ):
        """
        Forward pass through U-Net.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, in_channels, H, W)
        return_skips : bool
            If True, return (output, skips) for testing
        drop_skips : Iterable[int]
            Skip levels to zero out (for testing only)
        
        Returns
        -------
        torch.Tensor or tuple
            Output tensor or (output, skips)
        """
        m = 2 ** self.depth
        if x.shape[-2] % m or x.shape[-1] % m:
            raise ValueError(
                f"H and W must be divisible by {m}; got {tuple(x.shape[-2:])}"
            )
        
        drop = set(drop_skips)
        
        # Encoder
        h = self.stem(x)
        feats = [h]
        for down, blk in zip(self.downs, self.enc_blocks):
            h = blk(down(h))
            feats.append(h)
        
        h = feats.pop()
        skips = feats
        
        # Decoder
        for j, up in enumerate(self.ups):
            lvl = self.depth - 1 - j
            s = torch.zeros_like(skips[lvl]) if lvl in drop else skips[lvl]
            h = up(h, s)
        
        out = self.head(h)
        
        return (out, skips) if return_skips else out

