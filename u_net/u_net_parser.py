"""
© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.
"""

"""
Argument parser for U-Net.

Similar to ms_parser but with U-Net specific defaults.
"""

import os
import argparse
import torch
from dotenv import load_dotenv, find_dotenv
from pathlib import Path

load_dotenv(find_dotenv())

code_version = 0.00100
project_directory = os.getenv("project_directory")


def load_config():
    """Load config.json from project directory."""
    import json
    script_dir = Path(__file__).resolve()
    project_dir = script_dir.parent.parent
    config_json_path = project_dir / 'config.json'

    if not config_json_path.exists():
        raise FileNotFoundError(
            f"config.json not found at {config_json_path}\n"
            "Please create config.json in the project root directory."
        )

    with open(config_json_path, 'r') as f:
        config = json.load(f)

    config['project_dir'] = str(project_dir)
    return config


def parse_args(argv=None):
    """
    Parse command-line arguments for U-Net training.
    
    Parameters
    ----------
    argv : list, optional
        Argument list (for programmatic calls)
    
    Returns
    -------
    argparse.Namespace
        Parsed arguments
    """
    
    config = load_config()
    channels_opt = config['channels']

    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(description="U-Net properties.")

    # GPU PROPERTIES
    parser.add_argument("--gpu-device", default=0, type=int)

    # NETWORK PROPERTIES
    parser.add_argument("--net-name", default="U-Net", type=str)
    parser.add_argument("--scales", default=(32, 64, 128, 256, 512), type=tuple,
                       help="Channel scales for U-Net")

    # TRAINING PARAMETERS
    parser.add_argument("--train", default=True, type=str2bool)
    parser.add_argument("--LR", default=1e-4, type=float,
                       help="Learning rate (default: 1e-4)")
    parser.add_argument("--max-epochs", default=1000, type=int)
    parser.add_argument("--min-epochs", default=10, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--accumulate-grad-batches", default=1, type=int)
    parser.add_argument("--check-val-every-n-epoch", default=2, type=int)
    parser.add_argument("--gradient-clip-val", default=1.0, type=float)

    # EMA PARAMETERS
    parser.add_argument("--ema-decay", default=0.999, type=float,
                       help="EMA decay rate (default: 0.999)")
    parser.add_argument("--ema-warmup", default=True, type=str2bool,
                       help="Use EMA warmup (default: True)")

    # MODEL CHANNELS
    parser.add_argument("--channel", type=str, choices=channels_opt, default=None,
                       help="Channel configuration (e.g., base, base-ae-16)")

    # EVALUATION PARAMETERS
    parser.add_argument("--eval-only", action="store_true",
                       help="Run evaluation only (no training)")
    parser.add_argument("--model-loc", default=None, type=str,
                       help="Path to checkpoint for evaluation")
    parser.add_argument("--output-dir", default=None, type=str)

    # DATA PARAMETERS
    parser.add_argument("--data-loc", default='../../ms-data/', type=str)

    # SYSTEM CONFIGS
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpus", default=1, type=int)
    parser.add_argument("--num-workers", default=4, type=int)
    parser.add_argument("--num-nodes", default=1, type=int)
    
    # SITE MANAGEMENT
    parser.add_argument("--sites", type=str, nargs='+', required=True,
                       help='Site code(s) (e.g., fs_train fw_large qm)')
    parser.add_argument("--norm-const", type=float, default=46,
                       help='Normalization constant for CHM data (default: 46)')

    # MODEL TYPE (for future unified script)
    parser.add_argument("--model-type", type=str, default="unet",
                       choices=["unet", "msnet"],
                       help="Model type (default: unet)")

    args = parser.parse_args(argv)

    # GPU detection & accelerator setup
    print("Searching for a GPU...")
    print(torch.cuda.is_available())
    if not torch.cuda.is_available():
        args.gpus = None
        args.accelerator = "cpu"
    else:
        args.accelerator = "gpu"
    print(f'args.accelerator: {args.accelerator}')

    # Meta
    args.torch_version = torch.__version__
    args.code_version = code_version
    args.pc = os.environ.get("COMPUTERNAME", "PC")

    print("U-Net Arguments:", args)
    return args
