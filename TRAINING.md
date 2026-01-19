# Training Pipeline

This document describes the machine learning pipeline for Go board corner detection.

## Overview

The model detects the four corners of a Go board grid in images using a heatmap-based approach. Each corner is predicted as a Gaussian blob in a low-resolution heatmap, and the final coordinates are extracted via argmax.

## Architecture

### Model (`gobangen/ml/model.py`)

**CornerDetector** - A fully convolutional network that outputs 4 heatmaps (one per corner):

- **Backbone**: EfficientNet-B0 (pretrained on ImageNet) via `timm`
- **Decoder**: FPN-style decoder that fuses multi-scale features
  - Uses last 3 feature scales from backbone
  - Lateral 1x1 convolutions reduce channels to 128
  - Top-down pathway with bilinear upsampling and addition
  - 3x3 fusion convolutions with BatchNorm + ReLU
- **Output**: 4 heatmaps at 1/4 input resolution (output_stride=4)

Corner order: `top_left`, `top_right`, `bottom_left`, `bottom_right`

### Dataset (`gobangen/ml/dataset.py`)

**CornerDataset** loads images and generates Gaussian heatmap targets:

- Expects directory structure:
  ```
  data_dir/
    images/
      *.png
    labels/
      *.json  (must contain "grid_corners" field)
  ```
- Generates 2D Gaussian heatmaps centered at each corner (sigma=3.0 pixels)
- Handles coordinate scaling when transforms resize images

**Transforms**:
- Training: ColorJitter (brightness, contrast, saturation, hue) + ImageNet normalization
- Validation: ImageNet normalization only
- No geometric augmentations (would invalidate corner labels)

### Training (`gobangen/ml/train.py`)

**CornerDetectionModel** - PyTorch Lightning module:

- **Loss**: MSE between predicted and target heatmaps
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-5)
- **Scheduler**: Cosine annealing with linear warmup (5 epochs)
- **Callbacks**:
  - ModelCheckpoint: saves top 3 by `val_mean_corner_error`
  - EarlyStopping: patience=15 on `val_mean_corner_error`
  - LearningRateMonitor

**Metrics**:
- `mean_corner_error` / `max_corner_error`: L2 distance in pixels
- `corner_acc_Npx`: Fraction of corners within N pixels (N=5, 10, 20)
- Per-corner errors: `err_top_left`, `err_top_right`, etc.

## Usage

### Training

```bash
# Basic training
python scripts/train_model.py --data-dir output/dataset --epochs 100

# With a lighter backbone
python scripts/train_model.py --data-dir output/dataset --backbone mobilenetv3_small_100

# Full options
python scripts/train_model.py \
    --data-dir output/dataset \
    --backbone efficientnet_b0 \
    --batch-size 32 \
    --lr 1e-4 \
    --epochs 100 \
    --warmup-epochs 5 \
    --val-split 0.1 \
    --checkpoint-dir checkpoints \
    --log-dir logs
```

### Visualization

```bash
# Interactive visualization on dataset
python scripts/visualize_predictions.py \
    --checkpoint checkpoints/last.ckpt \
    --data-dir output/dataset

# Single image
python scripts/visualize_predictions.py \
    --checkpoint checkpoints/last.ckpt \
    --image test.png

# Save to file (non-interactive)
python scripts/visualize_predictions.py \
    --checkpoint checkpoints/last.ckpt \
    --data-dir output/dataset \
    --save output.png \
    --index 5
```

**Controls** (interactive mode):
- Left/Right arrows: Navigate images
- H: Toggle heatmap overlay
- Q/Escape: Quit

### TensorBoard

```bash
tensorboard --logdir logs
```

## Key Files

| File | Description |
|------|-------------|
| `gobangen/ml/model.py` | CornerDetector model and heatmap utilities |
| `gobangen/ml/dataset.py` | CornerDataset and transforms |
| `gobangen/ml/train.py` | CornerDetectionModel Lightning module |
| `scripts/train_model.py` | Training CLI |
| `scripts/visualize_predictions.py` | Interactive prediction visualizer |

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `backbone` | `efficientnet_b0` | timm backbone name |
| `output_stride` | 4 | Heatmap resolution = image_size / stride |
| `heatmap_sigma` | 3.0 | Gaussian blob std dev in heatmap pixels |
| `lr` | 1e-4 | Learning rate |
| `weight_decay` | 1e-5 | AdamW weight decay |
| `batch_size` | 32 | Training batch size |
| `warmup_epochs` | 5 | Linear LR warmup |
| `color_jitter` | 0.3 | Color augmentation intensity |

## Dependencies

```
torch
torchvision
pytorch-lightning
timm
pillow
matplotlib
```
