"""Machine learning components for Go board state extraction.

This module provides:
- GoBoardDataset: PyTorch dataset for loading rendered Go board images
- BoardStateExtractor: CNN model for predicting board state from images
- BoardStateModel: PyTorch Lightning module for training (requires pytorch-lightning)

Requirements:
- torch
- torchvision
- timm
- pytorch-lightning (optional, for training)
"""

from .dataset import (
    GoBoardDataset,
    get_train_transform,
    get_val_transform,
    split_dataset,
)
from .model import BoardStateExtractor, BoardStateExtractorSmall

__all__ = [
    "GoBoardDataset",
    "get_train_transform",
    "get_val_transform",
    "split_dataset",
    "BoardStateExtractor",
    "BoardStateExtractorSmall",
]

# BoardStateModel requires pytorch-lightning
try:
    from .train import BoardStateModel, train
    __all__.extend(["BoardStateModel", "train"])
except ImportError:
    pass
