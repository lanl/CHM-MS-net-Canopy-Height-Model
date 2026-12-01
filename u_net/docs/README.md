# U-Net for CHM Prediction

A 2D U-Net for Canopy Height Model prediction from satellite imagery.

## Quick Start - Dual Invocation Support

The training script supports **two equivalent methods**:

### Method 1: From Project Root
```bash
cd /path/to/CHM-MS-net-Canopy-Height-Model
python -m u_net.train --sites fs_train --channel base-ae-64 --max-epochs 500
```

### Method 2: From u_net Directory (MS-Net Style)
```bash
cd /path/to/CHM-MS-net-Canopy-Height-Model/u_net
python train.py --sites fs_train --channel base-ae-64 --max-epochs 500
```

**Both methods are fully equivalent!** Choose whichever matches your workflow.

---

## Architecture

- **Input**: 432×432 pixels, flexible channels (4-68)
- **Output**: 432×432 pixels, single-channel CHM
- **Parameters**: 10.92M
- **Channels**: 32→64→128→256→512→256→128→64→32
- **Downsampling**: Strided conv (k=3, s=2, pad=1)
- **Upsampling**: Transpose conv (k=2, s=2)
- **Normalization**: GroupNorm(8)
- **Activation**: SiLU
- **Skip Connections**: 4 concatenation levels

---

## Key Features

- ✅ Flexible input channels (4-68)
- ✅ EMA with warmup (decay 0.999)
- ✅ Hardware-aware precision (BF16/FP16/FP32)
- ✅ Multi-site training
- ✅ PyTorch Lightning integration
- ✅ Dual invocation support

---

## Dual Invocation Support ✅

U-Net training supports **two equivalent methods**:

### Method 1: From Project Root
```bash
cd /path/to/CHM-MS-net-Canopy-Height-Model
python -m u_net.train --sites fs_train --channel base-ae-64 --max-epochs 500
```

### Method 2: From u_net/ (MS-Net Style)
```bash
cd /path/to/CHM-MS-net-Canopy-Height-Model/u_net
python train.py --sites fs_train --channel base-ae-64 --max-epochs 500
```

Both produce identical results. Choose whichever matches your workflow!

## Examples

```bash
# Single site with base features
python -m u_net.train --sites fs_train --channel base

# Multi-site with AlphaEarth-16
python -m u_net.train --sites fs_train fw_train --channel base-ae-16

# Resume from checkpoint
python -m u_net.train --sites fs_train --channel base-ae-64 \
    --model-loc lightning_logs/fs_train_unet_model/version_0/checkpoints/best-val.ckpt

# Reduce batch size if GPU memory limited
python -m u_net.train --sites fs_train --channel base-ae-64 --batch-size 8
```

---

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--sites` | *required* | Site codes (e.g., fs_train) |
| `--channel` | *required* | Features (base, base-ae-16, etc.) |
| `--max-epochs` | 1000 | Maximum epochs |
| `--batch-size` | 32 | Batch size |
| `--LR` | 1e-4 | Learning rate |
| `--ema-decay` | 0.999 | EMA decay |
| `--model-loc` | None | Resume checkpoint |

Run `python -m u_net.train --help` for all options.

---

## Output

```
lightning_logs/
├── fs_train_unet_model/
│   └── version_0/
│       ├── checkpoints/
│       │   ├── best-val-epoch=XX-step=XXXXXX.ckpt
│       │   └── epoch-epoch=XX.ckpt
│       ├── hparams.yaml
│       └── events.out.tfevents...
```

---

## Monitoring

```bash
tensorboard --logdir lightning_logs
# Navigate to http://localhost:6006
```

---

## Troubleshooting

**GPU out of memory?**
```bash
python -m u_net.train --sites fs_train --channel base-ae-64 --batch-size 8
```

**Data directory not found?**
```bash
cd prepTrainInputs && python main2.py  # Run data prep first
```

**Import errors?**
```bash
conda activate SatCHMenv_0  # Activate environment
```

---

## Documentation

- **README.md** (this file) - Quick start
- **docs/DECISIONS.md** - Design decisions
- **docs/U_NET_FINAL_REPORT.md** - Full report

---

## Status

✅ Training ready | 🚧 Inference placeholder | v0.1.0

© 2026 Triad National Security, LLC
