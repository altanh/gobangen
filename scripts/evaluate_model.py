#!/usr/bin/env python3
"""CLI script for evaluating a trained board state extraction model.

Usage:
    python scripts/evaluate_model.py --checkpoint checkpoints/last.ckpt --data-dir output/dataset

    # Evaluate on a single image
    python scripts/evaluate_model.py --checkpoint checkpoints/last.ckpt --image output/test.png
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from gobangen.ml.dataset import GoBoardDataset, get_val_transform
from gobangen.ml.train import BoardStateModel


def evaluate_dataset(model, dataset, batch_size=32, num_workers=4, device="cuda"):
    """Evaluate model on a dataset.

    Returns:
        Dictionary with evaluation metrics
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    model.eval()
    model.to(device)

    total_intersections = 0
    correct_intersections = 0
    total_boards = 0
    perfect_boards = 0

    class_correct = {0: 0, 1: 0, 2: 0}
    class_total = {0: 0, 1: 0, 2: 0}

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, targets, _ = batch
            else:
                images, targets = batch

            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            if isinstance(logits, tuple):
                logits = logits[0]

            preds = logits.argmax(dim=1)

            # Intersection accuracy
            correct = (preds == targets)
            correct_intersections += correct.sum().item()
            total_intersections += targets.numel()

            # Board accuracy
            perfect = correct.all(dim=(1, 2))
            perfect_boards += perfect.sum().item()
            total_boards += targets.size(0)

            # Per-class accuracy
            for class_idx in range(3):
                mask = targets == class_idx
                class_total[class_idx] += mask.sum().item()
                class_correct[class_idx] += (preds[mask] == class_idx).sum().item()

    metrics = {
        "intersection_accuracy": correct_intersections / total_intersections,
        "board_accuracy": perfect_boards / total_boards,
        "total_boards": total_boards,
        "perfect_boards": perfect_boards,
    }

    class_names = ["empty", "black", "white"]
    for idx, name in enumerate(class_names):
        if class_total[idx] > 0:
            metrics[f"{name}_accuracy"] = class_correct[idx] / class_total[idx]
        else:
            metrics[f"{name}_accuracy"] = 0.0

    return metrics


def predict_single_image(model, image_path, device="cuda"):
    """Predict board state for a single image.

    Returns:
        19x19 numpy array with predicted state
    """
    model.eval()
    model.to(device)

    # Load and transform image
    transform = get_val_transform()
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        if isinstance(logits, tuple):
            logits = logits[0]
        pred = logits.argmax(dim=1).squeeze(0)

    return pred.cpu().numpy()


def format_board(grid):
    """Format a grid state as a visual board string."""
    symbols = {0: ".", 1: "X", 2: "O"}
    lines = []
    for y in range(grid.shape[0] - 1, -1, -1):  # Top to bottom
        row = " ".join(symbols[grid[y, x]] for x in range(grid.shape[1]))
        lines.append(f"{y:2d} {row}")
    # Column labels
    col_labels = "   " + " ".join(f"{x:1d}" if x < 10 else chr(ord('a') + x - 10) for x in range(grid.shape[1]))
    lines.append(col_labels)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained board state extraction model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        help="Directory containing dataset to evaluate",
    )
    parser.add_argument(
        "--image",
        type=str,
        help="Path to a single image to predict",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda, cpu, mps)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save predictions (JSON)",
    )

    args = parser.parse_args()

    if not args.data_dir and not args.image:
        parser.error("Either --data-dir or --image must be specified")

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = BoardStateModel.load_from_checkpoint(args.checkpoint)
    print(f"Model loaded (backbone: {model.hparams.backbone})")

    if args.image:
        # Single image prediction
        print(f"\nPredicting board state for {args.image}...")
        pred = predict_single_image(model, args.image, device=args.device)

        print("\nPredicted board state:")
        print(format_board(pred))

        # Count stones
        black_count = (pred == 1).sum()
        white_count = (pred == 2).sum()
        print(f"\nStone counts: Black={black_count}, White={white_count}")

        if args.output:
            result = {
                "image": args.image,
                "grid_state": pred.tolist(),
                "stone_counts": {"black": int(black_count), "white": int(white_count)},
            }
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"Saved prediction to {args.output}")

    if args.data_dir:
        # Dataset evaluation
        print(f"\nEvaluating on dataset from {args.data_dir}...")
        dataset = GoBoardDataset(
            args.data_dir,
            transform=get_val_transform(),
            return_coords=model.predict_coords,
        )
        print(f"Dataset size: {len(dataset)}")

        metrics = evaluate_dataset(
            model,
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
        )

        print("\nEvaluation Results:")
        print(f"  Intersection Accuracy: {metrics['intersection_accuracy']:.4f}")
        print(f"  Board Accuracy: {metrics['board_accuracy']:.4f}")
        print(f"  Perfect Boards: {metrics['perfect_boards']}/{metrics['total_boards']}")
        print(f"  Empty Accuracy: {metrics['empty_accuracy']:.4f}")
        print(f"  Black Accuracy: {metrics['black_accuracy']:.4f}")
        print(f"  White Accuracy: {metrics['white_accuracy']:.4f}")

        if args.output:
            with open(args.output, "w") as f:
                json.dump(metrics, f, indent=2)
            print(f"\nSaved metrics to {args.output}")


if __name__ == "__main__":
    main()
