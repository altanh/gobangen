#!/usr/bin/env python3
"""CLI script for training the corner detection model.

Usage:
    python scripts/train_model.py --data-dir output/dataset --epochs 100

    # Using a smaller backbone for faster training
    python scripts/train_model.py --data-dir output/dataset --backbone mobilenetv3_small_100
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from gobangen.ml.dataset import (
    CornerDataset,
    get_train_transform,
    get_val_transform,
    split_dataset,
)
from gobangen.ml.train import train


def main():
    parser = argparse.ArgumentParser(
        description="Train the Go board corner detection model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data arguments
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing images/ and labels/ subdirectories",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of data to use for validation",
    )

    # Model arguments
    parser.add_argument(
        "--backbone",
        type=str,
        default="efficientnet_b0",
        help="Model backbone (e.g., efficientnet_b0, mobilenetv3_small_100)",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Don't use pretrained weights",
    )
    parser.add_argument(
        "--output-stride",
        type=int,
        default=4,
        help="Output stride for heatmaps (image_size / heatmap_size)",
    )
    parser.add_argument(
        "--heatmap-sigma",
        type=float,
        default=3.0,
        help="Standard deviation of Gaussian blobs in heatmap pixels",
    )

    # Training arguments
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum training epochs",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="Weight decay",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=5,
        help="Number of warmup epochs",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )

    # Augmentation arguments
    parser.add_argument(
        "--color-jitter",
        type=float,
        default=0.3,
        help="Color jittering intensity",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable training augmentations",
    )

    # Hardware arguments
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        help="Accelerator (auto, cpu, gpu, mps)",
    )
    parser.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Number of devices to use",
    )

    # Output arguments
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Directory for training logs",
    )

    # Random seed
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    # Set seed
    import torch
    torch.manual_seed(args.seed)

    # Create transforms
    if args.no_augment:
        train_transform = get_val_transform()
    else:
        train_transform = get_train_transform(color_jitter=args.color_jitter)
    val_transform = get_val_transform()

    # Load dataset
    print(f"Loading dataset from {args.data_dir}...")
    full_dataset = CornerDataset(
        args.data_dir,
        transform=train_transform,
        output_stride=args.output_stride,
        heatmap_sigma=args.heatmap_sigma,
    )
    print(f"Found {len(full_dataset)} samples with grid_corners")

    # Split into train/val
    train_dataset, val_dataset = split_dataset(
        full_dataset,
        val_split=args.val_split,
        seed=args.seed,
    )
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Create validation dataset with val transform
    # Note: We need to wrap the subset to apply the correct transform
    val_dataset.dataset = CornerDataset(
        args.data_dir,
        transform=val_transform,
        output_stride=args.output_stride,
        heatmap_sigma=args.heatmap_sigma,
    )

    # Create output directories
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)

    # Train
    print("\nStarting training...")
    print(f"  Backbone: {args.backbone}")
    print(f"  Pretrained: {not args.no_pretrained}")
    print(f"  Output stride: {args.output_stride}")
    print(f"  Heatmap sigma: {args.heatmap_sigma}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Max epochs: {args.epochs}")
    print(f"  Accelerator: {args.accelerator}")
    print()

    model, trainer = train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        output_stride=args.output_stride,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
    )

    print("\nTraining complete!")
    print(f"Best checkpoint saved to: {args.checkpoint_dir}")
    print(f"Logs saved to: {args.log_dir}")


if __name__ == "__main__":
    main()
