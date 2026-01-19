"""Machine learning components for Go board corner detection.

This module provides:
- CornerDataset: PyTorch dataset for loading rendered Go board images with corner labels
- CornerDetector: Heatmap-based model for predicting board corner positions
- CornerDetectionModel: PyTorch Lightning module for training (requires pytorch-lightning)

Requirements:
- torch
- torchvision
- timm
- pytorch-lightning (optional, for training)
"""

from .dataset import (
    CornerDataset,
    get_train_transform,
    get_val_transform,
    split_dataset,
    CANONICAL_CORNER_ORDER,
    canonicalize_corners,
)
from .model import (
    CornerDetector,
    CORNER_ORDER,
    NUM_CORNERS,
    generate_gaussian_heatmap,
    generate_corner_heatmaps,
    heatmaps_to_coords,
    soft_argmax_2d,
    extract_corners_from_heatmap,
    sort_corners_by_position,
)

__all__ = [
    "CornerDataset",
    "get_train_transform",
    "get_val_transform",
    "split_dataset",
    "CANONICAL_CORNER_ORDER",
    "canonicalize_corners",
    "CornerDetector",
    "CORNER_ORDER",
    "NUM_CORNERS",
    "generate_gaussian_heatmap",
    "generate_corner_heatmaps",
    "heatmaps_to_coords",
    "soft_argmax_2d",
    "extract_corners_from_heatmap",
    "sort_corners_by_position",
]

# CornerDetectionModel requires pytorch-lightning
try:
    from .train import (
        CornerDetectionModel,
        train,
    )
    __all__.extend([
        "CornerDetectionModel",
        "train",
    ])
except ImportError:
    pass
