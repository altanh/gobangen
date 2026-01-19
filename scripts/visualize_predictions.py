#!/usr/bin/env python3
"""Interactive visualizer for corner detection predictions.

Usage:
    python scripts/visualize_predictions.py --checkpoint checkpoints/last.ckpt --data-dir output/dataset

    # Single image
    python scripts/visualize_predictions.py --checkpoint checkpoints/last.ckpt --image test.png

Controls:
    Left/Right arrows: Navigate between images
    H: Toggle heatmap overlay
    Q/Escape: Quit
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gobangen.ml.dataset import get_val_transform, CANONICAL_CORNER_ORDER, canonicalize_corners
from gobangen.ml.train import CornerDetectionModel
from gobangen.ml.model import extract_corners_from_heatmap


# Colors for each corner (using canonical screen-based order)
CORNER_COLORS = {
    "screen_top_left": "#FF0000",      # Red
    "screen_top_right": "#00FF00",     # Green
    "screen_bottom_left": "#0000FF",   # Blue
    "screen_bottom_right": "#FFFF00",  # Yellow
}


class CornerVisualizer:
    """Interactive visualizer for corner detection predictions."""

    def __init__(self, model, device="cpu", output_stride=4):
        self.model = model
        self.device = device
        self.output_stride = output_stride
        self.model.eval()
        self.model.to(device)

        # Visualization state
        self.images = []
        self.labels = []
        self.current_idx = 0
        self.show_heatmaps = True

        # Transform for model input
        self.transform = get_val_transform()

    def load_dataset(self, data_dir: Path):
        """Load images and labels from dataset directory."""
        images_dir = data_dir / "images"
        labels_dir = data_dir / "labels"

        for img_path in sorted(images_dir.glob("*.png")):
            label_path = labels_dir / f"{img_path.stem}.json"
            if label_path.exists():
                with open(label_path) as f:
                    label = json.load(f)
                if "grid_corners" in label:
                    self.images.append(img_path)
                    self.labels.append(label)

        print(f"Loaded {len(self.images)} images with corner labels")

    def load_single_image(self, image_path: Path):
        """Load a single image (no ground truth)."""
        self.images.append(image_path)
        self.labels.append(None)

    def predict(self, image_path: Path) -> tuple[np.ndarray, np.ndarray]:
        """Run model prediction on an image.

        Returns:
            corners: [4, 2] array of corner coordinates (x, y) sorted by screen position
            heatmap: [1, H', W'] array - single channel heatmap with all corners
        """
        img = Image.open(image_path).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            heatmap = self.model(img_tensor)  # [1, 1, H', W']
            corners = extract_corners_from_heatmap(heatmap, output_stride=self.output_stride)  # [1, 4, 2]

        return corners.squeeze(0).cpu().numpy(), heatmap.squeeze(0).cpu().numpy()

    def run(self):
        """Run the interactive visualizer."""
        if not self.images:
            print("No images to visualize!")
            return

        # Set up the figure with single heatmap panel
        self.fig = plt.figure(figsize=(14, 8))
        self.fig.canvas.manager.set_window_title("Corner Detection Visualizer")

        # Main image axes
        self.ax_main = self.fig.add_axes([0.05, 0.15, 0.55, 0.8])

        # Single heatmap axes (larger, on the right)
        self.ax_heatmap = self.fig.add_axes([0.65, 0.25, 0.30, 0.55])

        # Add navigation buttons
        from matplotlib.widgets import Button
        ax_prev = plt.axes([0.15, 0.02, 0.1, 0.04])
        ax_next = plt.axes([0.45, 0.02, 0.1, 0.04])
        ax_toggle = plt.axes([0.30, 0.02, 0.12, 0.04])

        self.btn_prev = Button(ax_prev, "Prev")
        self.btn_next = Button(ax_next, "Next")
        self.btn_toggle = Button(ax_toggle, "Toggle HM")

        self.btn_prev.on_clicked(lambda _: self.prev_image())
        self.btn_next.on_clicked(lambda _: self.next_image())
        self.btn_toggle.on_clicked(lambda _: self.toggle_heatmaps())

        # Keyboard navigation
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        # Show first image
        self.update_display()
        plt.show()

    def on_key(self, event):
        """Handle keyboard events."""
        if event.key in ["right", "n"]:
            self.next_image()
        elif event.key in ["left", "p"]:
            self.prev_image()
        elif event.key == "h":
            self.toggle_heatmaps()
        elif event.key in ["q", "escape"]:
            plt.close(self.fig)

    def next_image(self):
        self.current_idx = (self.current_idx + 1) % len(self.images)
        self.update_display()

    def prev_image(self):
        self.current_idx = (self.current_idx - 1) % len(self.images)
        self.update_display()

    def toggle_heatmaps(self):
        self.show_heatmaps = not self.show_heatmaps
        self.update_display()

    def update_display(self):
        """Update the visualization."""
        # Clear all axes
        self.ax_main.clear()
        self.ax_heatmap.clear()

        img_path = self.images[self.current_idx]
        label = self.labels[self.current_idx]

        # Load and display image
        img = Image.open(img_path).convert("RGB")
        img_array = np.array(img)
        self.ax_main.imshow(img_array)

        # Get prediction
        pred_corners, heatmap = self.predict(img_path)

        # Get ground truth if available (canonicalized to match prediction order)
        gt_corners_canonical = None
        if label and "grid_corners" in label:
            gt_corners_dict = {k: v for k, v in label["grid_corners"].items()}
            # Canonicalize ground truth to match prediction order
            gt_corners_canonical = canonicalize_corners(gt_corners_dict)

        # Calculate error if we have ground truth
        error_str = ""
        if gt_corners_canonical:
            errors = []
            for i in range(4):
                gt = np.array(gt_corners_canonical[i])
                pred = pred_corners[i]
                err = np.linalg.norm(pred - gt)
                errors.append(err)
            mean_err = np.mean(errors)
            max_err = np.max(errors)
            error_str = f" | Mean err: {mean_err:.1f}px, Max: {max_err:.1f}px"

        # Draw corners on main image
        self.draw_corners(pred_corners, gt_corners_canonical)

        # Draw heatmap
        if self.show_heatmaps:
            self.draw_heatmap(heatmap, img.size)

        # Title
        hm_status = "ON" if self.show_heatmaps else "OFF"
        self.ax_main.set_title(
            f"[{self.current_idx + 1}/{len(self.images)}] {img_path.name}{error_str}\n"
            f"Heatmap: {hm_status} | Pred: X, GT: O"
        )

        # Set axis limits
        w, h = img.size
        self.ax_main.set_xlim(-10, w + 10)
        self.ax_main.set_ylim(h + 10, -10)
        self.ax_main.axis("off")

        self.fig.canvas.draw_idle()

    def draw_corners(self, pred_corners, gt_corners=None):
        """Draw predicted and ground truth corners on the main image.

        Args:
            pred_corners: [4, 2] array of predicted corners in canonical order
            gt_corners: Optional list of 4 [x, y] ground truth corners in canonical order
        """
        marker_size = 15
        line_width = 2

        # Draw predicted corners (in canonical screen order)
        for i, name in enumerate(CANONICAL_CORNER_ORDER):
            px, py = pred_corners[i]
            color = CORNER_COLORS[name]

            # Draw X marker for prediction
            self.ax_main.plot(px, py, "x", color=color, markersize=marker_size,
                             markeredgewidth=line_width, label=f"Pred {name}" if i == 0 else "")

            # Add label
            offset = 15
            short_name = name.replace("screen_", "").replace("_", "\n")
            self.ax_main.annotate(
                short_name,
                (px, py),
                xytext=(offset, offset),
                textcoords="offset points",
                fontsize=8,
                color=color,
                fontweight="bold",
            )

        # Draw ground truth corners if available (also in canonical order)
        if gt_corners:
            for i, name in enumerate(CANONICAL_CORNER_ORDER):
                gx, gy = gt_corners[i]
                color = CORNER_COLORS[name]

                # Draw circle marker for ground truth
                circle = patches.Circle(
                    (gx, gy), radius=8,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=line_width,
                )
                self.ax_main.add_patch(circle)

                # Draw line connecting prediction to ground truth
                px, py = pred_corners[i]
                self.ax_main.plot([px, gx], [py, gy], "--", color=color,
                                 linewidth=1, alpha=0.7)

        # Draw quadrilateral connecting predicted corners
        # Canonical order: TL(0), TR(1), BL(2), BR(3)
        # Quad order: TL -> TR -> BR -> BL -> TL
        quad_indices = [0, 1, 3, 2, 0]
        quad_x = [pred_corners[i][0] for i in quad_indices]
        quad_y = [pred_corners[i][1] for i in quad_indices]
        self.ax_main.plot(quad_x, quad_y, "-", color="white", linewidth=1, alpha=0.5)

    def draw_heatmap(self, heatmap, img_size):
        """Draw the single-channel heatmap in the side panel."""
        w, h = img_size
        hm = heatmap[0]  # Remove channel dimension [1, H, W] -> [H, W]
        hm_h, hm_w = hm.shape

        # Normalize heatmap for display
        hm_display = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)

        self.ax_heatmap.imshow(hm_display, cmap="hot", aspect="auto")
        self.ax_heatmap.set_title("Corner Heatmap", fontsize=11)
        self.ax_heatmap.axis("off")

        # Mark the top 4 peak locations using simple peak detection
        from scipy import ndimage
        # Apply a small maximum filter for NMS
        data_max = ndimage.maximum_filter(hm, size=5)
        peaks = (hm == data_max) & (hm > hm.max() * 0.1)
        peak_coords = np.argwhere(peaks)

        if len(peak_coords) > 0:
            # Get values at peaks and sort by value
            peak_values = [hm[y, x] for y, x in peak_coords]
            sorted_idx = np.argsort(peak_values)[::-1][:4]  # Top 4

            for idx in sorted_idx:
                y, x = peak_coords[idx]
                self.ax_heatmap.plot(x, y, "+", color="cyan", markersize=12, markeredgewidth=2)


def main():
    parser = argparse.ArgumentParser(
        description="Interactive visualizer for corner detection predictions",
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
        help="Directory containing dataset",
    )
    parser.add_argument(
        "--image",
        type=str,
        help="Path to a single image",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use (cuda, cpu, mps)",
    )
    parser.add_argument(
        "--save",
        type=str,
        help="Save visualization to file instead of interactive mode",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Image index to visualize when using --save",
    )

    args = parser.parse_args()

    if not args.data_dir and not args.image:
        parser.error("Either --data-dir or --image must be specified")

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = CornerDetectionModel.load_from_checkpoint(args.checkpoint)
    output_stride = model.hparams.get("output_stride", 4)
    print(f"Model loaded (backbone: {model.hparams.backbone}, stride: {output_stride})")

    # Create visualizer
    viz = CornerVisualizer(model, device=args.device, output_stride=output_stride)

    # Load data
    if args.data_dir:
        viz.load_dataset(Path(args.data_dir))
    if args.image:
        viz.load_single_image(Path(args.image))

    # Save mode or interactive mode
    if args.save:
        viz.current_idx = args.index % len(viz.images)

        # Set up figure for saving
        viz.fig = plt.figure(figsize=(14, 8))
        viz.ax_main = viz.fig.add_axes([0.05, 0.15, 0.55, 0.8])
        viz.ax_heatmap = viz.fig.add_axes([0.65, 0.25, 0.30, 0.55])

        viz.update_display()
        viz.fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {args.save}")
    else:
        print("\nControls:")
        print("  Left/Right arrows: Navigate")
        print("  H: Toggle heatmaps")
        print("  Q/Escape: Quit")
        print()
        viz.run()


if __name__ == "__main__":
    main()
