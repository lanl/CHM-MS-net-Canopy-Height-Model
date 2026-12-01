from __future__ import annotations

"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

"""
U-Net PyTorch Lightning Module.
"""

import torch
import torch.nn.functional as F
from torch.optim import Adam
from pytorch_lightning import LightningModule

try:
    from .models.unet import UNet
    from .training.ema import EMA
except (ImportError, ModuleNotFoundError):
    from models.unet import UNet
    from training.ema import EMA


class U_Net(LightningModule):
    """
    U-Net Lightning Module for CHM prediction.
    
    Parameters
    ----------
    net_name : str
        Network name
    in_channels : int
        Number of input channels (flexible based on features)
    out_channels : int
        Number of output channels (default: 1 for CHM)
    scales : tuple
        Channel progression (default: (32, 64, 128, 256, 512))
    lr : float
        Learning rate (default: 1e-4)
    ema_decay : float
        EMA decay (default: 0.999)
    ema_warmup : bool
        Use EMA warmup (default: True)
    hparams : dict
        Additional hyperparameters
    """
    
    def __init__(
        self,
        net_name: str = 'U-Net',
        in_channels: int = 68,
        out_channels: int = 1,
        scales: tuple = (32, 64, 128, 256, 512),
        lr: float = 1e-4,
        ema_decay: float = 0.999,
        ema_warmup: bool = True,
        hparams: dict = None,
    ):
        super().__init__()
        
        self.save_hyperparameters(
            "net_name", "in_channels", "out_channels", "scales",
            "lr", "ema_decay", "ema_warmup"
        )
        if hparams:
            self.save_hyperparameters(hparams)
        
        self.net_name = net_name
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scales = scales
        self.lr = lr
        
        self.model = UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            scales=scales,
        )
        
        self.ema = None
        self.ema_decay = ema_decay
        self.ema_warmup = ema_warmup
    
    def forward(self, x_list: list, masks: list = None) -> torch.Tensor:
        """Forward pass. Extracts finest scale from x_list."""
        x_finest = x_list[-1]
        return self.model(x_finest)
    
    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Training step with MSE loss."""
        sample, masks, xy = batch['train']
        x, y = xy[0], xy[1]
        
        y_pred = self(x, masks)
        y_target = y[-1]
        
        loss = F.mse_loss(y_pred.float(), y_target.float())
        
        self.log("loss", loss, on_step=True, on_epoch=True, 
                 prog_bar=True, logger=True, rank_zero_only=True)
        
        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update EMA after each training batch."""
        if self.ema is None and self.training:
            self.ema = EMA(self.model, decay=self.ema_decay, warmup=self.ema_warmup)
            print(f"EMA initialized: decay={self.ema_decay}, warmup={self.ema_warmup}")
        
        if self.ema is not None and self.training:
            self.ema.update(self.model)
    
    def validation_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """Validation step using EMA weights."""
        sample, masks, xy = batch
        x, y = xy[0], xy[1]
        
        if self.ema is not None:
            with torch.no_grad():
                x_finest = x[-1]
                y_pred = self.ema.module(x_finest)
        else:
            y_pred = self(x, masks)
        
        y_target = y[-1]
        loss = F.mse_loss(y_pred.float(), y_target.float())
        
        self.log("val_loss", loss, on_step=True, on_epoch=True, 
                 prog_bar=True, logger=True, rank_zero_only=True)
        
        return loss
    
    def configure_optimizers(self):
        """Configure Adam optimizer."""
        return Adam(self.parameters(), lr=self.lr)
    
    def num_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

