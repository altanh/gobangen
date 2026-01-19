"""Dataset classes for corner detection training."""

import json
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .model import generate_corner_heatmaps, CORNER_ORDER


# Canonical corner order based on screen position (not board position)
# This ensures consistent channel assignment regardless of camera angle
CANONICAL_CORNER_ORDER = ["screen_top_left", "screen_top_right", "screen_bottom_left", "screen_bottom_right"]


def canonicalize_corners(corners: dict[str, list[float]]) -> list[list[float]]:
    """Reorder corners by their screen position for consistent channel assignment.

    The corners are sorted so that:
    - Channel 0: top-left of screen (smallest y, then smallest x)
    - Channel 1: top-right of screen (smallest y, then largest x)
    - Channel 2: bottom-left of screen (largest y, then smallest x)
    - Channel 3: bottom-right of screen (largest y, then largest x)

    This ensures the model always predicts corners in a consistent visual order,
    regardless of the camera angle which affects where board corners appear on screen.

    Args:
        corners: Dictionary with corner names (from board coords) mapping to [x, y] screen coords

    Returns:
        List of 4 [x, y] coordinates in canonical screen order
    """
    # Extract all corner coordinates
    points = [corners[name] for name in CORNER_ORDER]

    # Sort by y (top to bottom), then by x (left to right)
    # First, separate into top two and bottom two by y coordinate
    sorted_by_y = sorted(points, key=lambda p: p[1])

    top_two = sorted_by_y[:2]
    bottom_two = sorted_by_y[2:]

    # Sort each pair by x to get left/right
    top_two = sorted(top_two, key=lambda p: p[0])
    bottom_two = sorted(bottom_two, key=lambda p: p[0])

    # Return in canonical order: TL, TR, BL, BR
    return [top_two[0], top_two[1], bottom_two[0], bottom_two[1]]


class CornerDataset(Dataset):
    """Dataset for Go board corner detection.

    Loads images and generates Gaussian heatmap targets for corner detection.

    Args:
        data_dir: Directory containing 'images/' and 'labels/' subdirectories
        transform: Optional transform to apply to images
        output_stride: Ratio of image size to heatmap size (default 4)
        heatmap_sigma: Standard deviation of Gaussian blobs in heatmap pixels
    """

    def __init__(
        self,
        data_dir: str | Path,
        transform: Callable | None = None,
        output_stride: int = 4,
        heatmap_sigma: float = 3.0,
    ):
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "images"
        self.labels_dir = self.data_dir / "labels"
        self.transform = transform
        self.output_stride = output_stride
        self.heatmap_sigma = heatmap_sigma

        # Find all image files with valid labels containing grid_corners
        self.samples = []
        for img_path in sorted(self.images_dir.glob("*.png")):
            label_path = self.labels_dir / f"{img_path.stem}.json"
            if label_path.exists():
                with open(label_path) as f:
                    label = json.load(f)
                if "grid_corners" in label:
                    self.samples.append(img_path)

        if not self.samples:
            raise ValueError(
                f"No PNG images with grid_corners found in {self.images_dir}. "
                "Make sure to generate dataset with screen coordinates."
            )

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

        # Get grid corners
        corners = label["grid_corners"]

        # Apply transforms to image
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        # Get transformed image size (after transforms, before any resize)
        # If transform includes resize, img shape will reflect that
        _, img_h_t, img_w_t = img.shape

        # Calculate heatmap size
        heatmap_h = img_h_t // self.output_stride
        heatmap_w = img_w_t // self.output_stride

        # Scale corners if image was resized by transform
        # Original corners are in original image coordinates
        scale_x = img_w_t / img_w
        scale_y = img_h_t / img_h
        scaled_corners = {
            k: [v[0] * scale_x, v[1] * scale_y] for k, v in corners.items()
        }

        # Canonicalize corners by screen position for consistent ordering
        canonical_corners = canonicalize_corners(scaled_corners)

        # Generate single-channel heatmap with peaks at all corners
        heatmap = generate_corner_heatmaps(
            canonical_corners,
            heatmap_size=(heatmap_h, heatmap_w),
            image_size=(img_h_t, img_w_t),
            sigma=self.heatmap_sigma,
        )

        # Return canonicalized corner coordinates for metric computation
        # Shape: [4, 2] in screen order: TL, TR, BL, BR
        corner_coords = torch.tensor(canonical_corners, dtype=torch.float32)

        return img, heatmap, corner_coords


def get_train_transform(
    color_jitter: float = 0.3,
    normalize: bool = True,
) -> transforms.Compose:
    """Get training data augmentation transform.

    Only color augmentations are used - no geometric transforms since
    they would change corner positions.

    Args:
        color_jitter: Intensity of color jittering (brightness, contrast, saturation)
        normalize: Whether to apply ImageNet normalization
    """
    transform_list = [
        transforms.ColorJitter(
            brightness=color_jitter,
            contrast=color_jitter,
            saturation=color_jitter,
            hue=color_jitter * 0.1,  # Small hue variation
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
    dataset: CornerDataset,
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
