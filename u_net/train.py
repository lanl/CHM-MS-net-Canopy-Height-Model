"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

"""
U-Net Training Script.

Main training orchestration for U-Net model with multi-site support,
EMA, and hardware-aware precision.

Supports dual invocation:
  1. From project root: python -m u_net.train --sites fs_train --channel base
  2. From u_net dir:   python train.py --sites fs_train --channel base
"""

import os
import sys
import io
from glob import glob as gb
from dotenv import load_dotenv, find_dotenv

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

# Ensure parent directory is in sys.path for cross-module imports
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import from within u_net package
try:
    from .unet_lightning import U_Net
    from .u_net_parser import parse_args
except (ImportError, ModuleNotFoundError):
    from unet_lightning import U_Net
    from u_net_parser import parse_args

# Import from parent directory (cross-module)
from site_config import load_site_config
from ms_net.pore_utils_2D import get_dataloader, load_hparams, num_input_channels
from prepTrainInputs.utils import order_sites



def setup_environment():
    """
    Read .env and find project directory and site.
    
    Returns
    -------
    directory : str
        Path to project directory
    site : str
        Site being processed
    """
    dotenv_path = find_dotenv()
    load_dotenv(dotenv_path)
    directory = os.getenv('project_path')
    site = os.getenv('site')
    return directory, site


def setup_params(sites):
    """
    Setup parameters for multiple sites.
    
    Parameters
    ----------
    sites : list of str
        List of site codes (e.g., ['fs_train', 'fw_large', 'qm'])
    
    Returns
    -------
    params : namespace
        Parameters including multi-site data path mapping
    """
    params = parse_args()
    
    # Store sites list
    params.sites = sites
    
    # Build data path mapping for each site
    params.data_paths = {}
    for site in sites:
        site_config = load_site_config(site)
        site_data_path = site_config['data_path']
        
        if not os.path.exists(site_data_path):
            raise ValueError(
                f"Data directory for site '{site}' not found: {site_data_path}\n"
                f"Run prepTrainInputs/main2.py for this site first."
            )
        params.data_paths[site] = site_data_path
        print(f"Site '{site}' data path: {site_data_path}")
    
    channel = params.channel
    if not channel:
        raise ValueError("Model channel cannot be empty or missing.")
    else:
        if channel == 'base':
            params.x_array = ['wvimg', 'solar', 'sensor', 'dem']
        else:
            params.x_array = ['wvimg', 'solar', 'sensor', 'dem', channel]
    
    params.y_array = ['chm']
    params.x_xform = [None] * len(params.x_array)
    params.y_xform = [None]
    params.c_xform = [None]

    return params


def load_sample_lists(sites, data_paths):
    """
    Load and combine training/validation sample lists from multiple sites.
    
    Parameters
    ----------
    sites : list of str
        List of site codes
    data_paths : dict
        Mapping of site codes to data directory paths
    
    Returns
    -------
    train_samples : list of str
        Combined training samples with site prefixes
    val_samples : list of str
        Combined validation samples with site prefixes
    """
    train_samples = []
    val_samples = []
    
    for site in sites:
        site_train_list = os.path.join(data_paths[site], f'{site}_trainlist.txt')
        site_val_list = os.path.join(data_paths[site], f'{site}_vallist.txt')
        
        if not os.path.exists(site_train_list):
            raise ValueError(
                f"Training list not found for site '{site}': {site_train_list}\n"
                f"Run prepTrainInputs/main2.py for this site first."
            )
        
        if not os.path.exists(site_val_list):
            raise ValueError(
                f"Validation list not found for site '{site}': {site_val_list}\n"
                f"Run prepTrainInputs/main2.py for this site first."
            )
        
        # Read and prefix samples with site code
        with open(site_train_list, 'r') as f:
            site_train_samples = [f"{site}:{line.strip()}" for line in f if line.strip()]
            train_samples.extend(site_train_samples)
        
        with open(site_val_list, 'r') as f:
            site_val_samples = [f"{site}:{line.strip()}" for line in f if line.strip()]
            val_samples.extend(site_val_samples)
    
    print(f"Loaded {len(train_samples)} training samples from {len(sites)} site(s)")
    print(f"Loaded {len(val_samples)} validation samples from {len(sites)} site(s)")
    
    return train_samples, val_samples


def setup_net_dict(params):
    """
    Create dictionary for hyperparameters of the neural network.
    
    Parameters
    ----------
    params : namespace
        Specific arguments for the neural network
    
    Returns
    -------
    net_dict : dict
        Dictionary of hyperparameters
    """
    net_dict = vars(params).copy()
    
    # Remove runtime data that shouldn't be in hparams.yaml
    runtime_keys = ['train_samples', 'val_samples', 'train_list', 'val_list']
    for key in runtime_keys:
        net_dict.pop(key, None)
    
    # Add normalization stats (match MS-Net format)
    net_dict['uz_stats'] = {'scalar': 1}
    net_dict['edist_stats'] = {'scalar': 2.7}
    net_dict['c_stats'] = {'scalar': 1}
    net_dict['p_stats'] = {'scalar': 0}
    net_dict['D_stats'] = {'scalar': 0}
    
    # Add U-Net specific params
    net_dict['num_scales'] = 5  # For dataloader (5 scales = 4 downsamples)
    
    return net_dict


def get_optimal_precision():
    """
    Determine optimal precision based on GPU hardware support.
    
    Returns
    -------
    str
        Precision mode: "bf16-mixed", "16-mixed", or "32"
    """
    if not torch.cuda.is_available():
        print("No GPU detected, using FP32 precision")
        return "32"
    
    try:
        if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"GPU {gpu_name} supports BF16 - using bf16-mixed precision")
            return "bf16-mixed"
        else:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"GPU {gpu_name} does not support BF16 - falling back to FP16-mixed")
            return "16-mixed"
    except Exception as e:
        print(f"Could not detect GPU capabilities: {e}, using FP16-mixed as safe default")
        return "16-mixed"


def setup_trainer(params, site, net_dict=None, new_model=False):
    """
    Setup PyTorch Lightning trainer with site-specific logging.
    
    Parameters
    ----------
    params : namespace
        Training parameters
    site : str
        Site code for logging directory
    net_dict : dict, optional
        Hyperparameters dictionary
    new_model : bool
        Whether this is a new model (needs hparams logging)
    
    Returns
    -------
    Trainer
        Configured PyTorch Lightning trainer
    """
    cbs = [
        # Save best model based on val_loss
        ModelCheckpoint(
            monitor="val_loss",
            filename="best-val-{epoch:02d}-{step:07d}",
            save_top_k=1,
            mode="min",
            save_on_train_epoch_end=False  
        ),

        # Save every 10 epochs
        ModelCheckpoint(
            filename="epoch-{epoch:02d}",
            save_on_train_epoch_end=True,
            every_n_epochs=10,
            save_top_k=-1, 
        ),
    ] 
    
    # Create site-specific logger for U-Net
    logger = TensorBoardLogger(
        save_dir="lightning_logs",
        name=f"{site}_unet_model",
        version=None
    )
    
    # Log hyperparameters for new models
    if new_model and net_dict is not None:
        logger.log_hyperparams(net_dict)

    print(f"Models will be saved to: lightning_logs/{site}_unet_model/")
    
    # Get hardware-optimal precision
    precision = get_optimal_precision()

    return Trainer(
        max_epochs=params.max_epochs,
        callbacks=cbs,
        logger=logger,
        plugins=None,
        precision=precision,
        devices=[params.gpu_device],
        accelerator="gpu",
        log_every_n_steps=10,
        gradient_clip_val=params.gradient_clip_val,
    )


def train_main(sites, NORM_CONST):
    """
    Main training function supporting multiple sites.
    
    Parameters
    ----------
    sites : list of str
        List of site codes to train on
    NORM_CONST : float
        Normalization constant for CHM
    """
    directory, env_site = setup_environment()
    params = setup_params(sites)
    
    # Load sample lists separately (not part of params/net_dict)
    train_samples, val_samples = load_sample_lists(sites, params.data_paths)
    
    net_dict = setup_net_dict(params)

    if not params.model_loc:
        # Create new U-Net model
        model = U_Net(
            net_name=params.net_name,
            in_channels=num_input_channels(params.x_array),
            out_channels=1,
            scales=params.scales,
            lr=params.LR,
            ema_decay=params.ema_decay,
            ema_warmup=params.ema_warmup,
            hparams=net_dict,
        )
        print(f"New U-Net instantiated")
        print(f"  - Input channels: {num_input_channels(params.x_array)}")
        print(f"  - Scales: {params.scales}")
        print(f"  - Learning rate: {params.LR}")
        print(f"  - EMA decay: {params.ema_decay}")
        new_model = True

    else:
        checkpoint_path = params.model_loc
        if not os.path.isfile(checkpoint_path):
            raise ValueError(f"Checkpoint not found: {checkpoint_path}")
        
        model = U_Net.load_from_checkpoint(checkpoint_path)
        print(f"U-Net loaded from checkpoint: {checkpoint_path}")
        new_model = False
    
    print(f"new_model: {new_model}")
    
    # Determine model name for logging
    if len(sites) == 1:
        model_name = sites[0]
    else:
        model_name = order_sites(sites)
        model_name = f"multisite_{model_name}"
    
    print("\nLoading validation samples...")
    val_dataloader = get_dataloader(
        net_dict, ['val'],
        data_path=params.data_paths,
        NORM_CONST=NORM_CONST,
        train_samples=train_samples,
        val_samples=val_samples
    )
    
    if not params.eval_only and new_model:
        print("Training and Evaluating")
        print("\nLoading training samples...")
        train_dataloader = get_dataloader(
            net_dict, ['train'],
            data_path=params.data_paths,
            NORM_CONST=NORM_CONST,
            train_samples=train_samples,
            val_samples=val_samples
        )
        trainer = setup_trainer(
            params,
            model_name,
            net_dict=net_dict,
            new_model=new_model
        )
        try:
            trainer.fit(model, train_dataloader, val_dataloader['val'])
        except KeyboardInterrupt:
            print("\nTraining stopped by user (Ctrl+C).")
    else:
        print("Only Evaluating")
    
    print(f"\nTraining complete for {model_name}")
    print(f"Best checkpoint saved to: lightning_logs/{model_name}_unet_model/")


def main():
    """Main entry point."""
    params = parse_args()
    
    sites = params.sites
    if not sites:
        raise ValueError("Sites cannot be empty or missing.")
    print(f"Training on site(s): {', '.join(sites)}")
    
    for site in sites:
        site_config = load_site_config(site)
        data_path = site_config['data_path']
        if not os.path.exists(data_path):
            raise ValueError(
                f"Data directory not found for site '{site}': {data_path}\n"
                f"Run data preparation for this site first."
            )
        print(f"Site '{site}' data directory: {data_path}")
    
    NORM_CONST = getattr(params, 'norm_const', 46)
    train_main(sites=sites, NORM_CONST=NORM_CONST)


if __name__ == '__main__':
    main()


