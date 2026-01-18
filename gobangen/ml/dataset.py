"""Dataset classes for Go board state extraction training."""

import json
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class GoBoardDataset(Dataset):
    """Dataset for Go board images and their grid state labels.

    Args:
        data_dir: Directory containing 'images/' and 'labels/' subdirectories
        transform: Optional transform to apply to images
        return_coords: Whether to also return screen coordinates (if available)
    """

    def __init__(
        self,
        data_dir: str | Path,
        transform: Callable | None = None,
        return_coords: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "images"
        self.labels_dir = self.data_dir / "labels"
        self.transform = transform
        self.return_coords = return_coords

        # Find all image files
        self.samples = sorted(self.images_dir.glob("*.png"))
        if not self.samples:
            raise ValueError(f"No PNG images found in {self.images_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        # Load image
        img_path = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

        # Load label
        label_path = self.labels_dir / f"{img_path.stem}.json"
        with open(label_path) as f:
            label = json.load(f)

        # Grid state: 19x19 array where 0=empty, 1=black, 2=white
        grid = torch.tensor(label["grid_state"], dtype=torch.long)

        # Apply transforms
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        # Optionally return screen coordinates
        if self.return_coords and "screen_coords" in label:
            # screen_coords: [19, 19, 3] where [x, y, visibility]
            coords = torch.tensor(label["screen_coords"], dtype=torch.float)
            # Normalize to [0, 1]
            coords[..., 0] /= img_w
            coords[..., 1] /= img_h
            # Return as [2, 19, 19] (x, y channels)
            coords_xy = coords[..., :2].permute(2, 0, 1)
            return img, grid, coords_xy

        return img, grid


def get_train_transform(
    color_jitter: float = 0.2,
    normalize: bool = True,
) -> transforms.Compose:
    """Get training data augmentation transform.

    Args:
        color_jitter: Intensity of color jittering (brightness, contrast, saturation)
        normalize: Whether to apply ImageNet normalization
    """
    transform_list = [
        transforms.ColorJitter(
            brightness=color_jitter,
            contrast=color_jitter,
            saturation=color_jitter,
        ),
        transforms.ToTensor(),
    ]

    if normalize:
        transform_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        )

    return transforms.Compose(transform_list)


def get_val_transform(normalize: bool = True) -> transforms.Compose:
    """Get validation/inference transform (no augmentation).

    Args:
        normalize: Whether to apply ImageNet normalization
    """
    transform_list = [transforms.ToTensor()]

    if normalize:
        transform_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        )

    return transforms.Compose(transform_list)


def split_dataset(
    dataset: GoBoardDataset,
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[Dataset, Dataset]:
    """Split dataset into train and validation sets.

    Args:
        dataset: Full dataset to split
        val_split: Fraction of data for validation (0-1)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    n_total = len(dataset)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=generator
    )

    return train_dataset, val_dataset
