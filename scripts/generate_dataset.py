"""Generate ML training dataset of rendered Go boards.

Usage:
    blender --background --python scripts/generate_dataset.py -- [options]

Options:
    --num-samples N     Number of samples to generate (default: 100)
    --output-dir DIR    Output directory (default: output/dataset)
    --seed N            Random seed for reproducibility
    --board-size N      Board size (default: 19)
    --min-stones N      Minimum stones per board (default: 0)
    --max-stones N      Maximum stones per board (default: board_size^2)
    --resolution N      Image resolution NxN (default: 512)
    --engine ENGINE     Render engine: BLENDER_EEVEE or CYCLES (default: BLENDER_EEVEE)
    --hdri-dir DIR      Directory containing .hdr/.exr files for environment maps
    --hdri-prob FLOAT   Probability of using HDRI per sample (default: 1.0)

Example:
    blender --background --python scripts/generate_dataset.py -- --num-samples 1000 --seed 42

    # With HDRI environments:
    blender --background --python scripts/generate_dataset.py -- --num-samples 100 --hdri-dir assets/hdri
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gobangen import GoBoard, RenderStyle, GoBoardRenderer
from gobangen.dataset import (
    DatasetGenerator,
    BoardGeneratorConfig,
    StyleRanges,
    style_to_dict,
    save_label,
    save_metadata,
    extract_grid_corners,
)


def parse_args():
    """Parse command line arguments after '--'."""
    # Find arguments after '--' (Blender passes script args this way)
    try:
        idx = sys.argv.index("--")
        args = sys.argv[idx + 1 :]
    except ValueError:
        args = []

    parser = argparse.ArgumentParser(description="Generate Go board ML dataset")
    parser.add_argument(
        "--num-samples", type=int, default=100, help="Number of samples to generate"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/dataset",
        help="Output directory",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducibility"
    )
    parser.add_argument("--board-size", type=int, default=19, help="Board size")
    parser.add_argument(
        "--min-stones", type=int, default=0, help="Minimum stones per board"
    )
    parser.add_argument(
        "--max-stones",
        type=int,
        default=None,
        help="Maximum stones per board (default: board_size^2)",
    )
    parser.add_argument(
        "--resolution", type=int, default=512, help="Image resolution (NxN)"
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="BLENDER_EEVEE",
        choices=["BLENDER_EEVEE", "CYCLES"],
        help="Render engine",
    )
    parser.add_argument(
        "--hdri-dir",
        type=str,
        default=None,
        help="Directory containing .hdr/.exr files for environment maps",
    )
    parser.add_argument(
        "--hdri-prob",
        type=float,
        default=1.0,
        help="Probability of using HDRI per sample (0-1, default: 1.0)",
    )

    return parser.parse_args(args)


def corners_visible(screen_coords: list, board_size: int, resolution: int) -> bool:
    """Check if all 4 grid corners are within screen bounds.

    Args:
        screen_coords: Full grid of [x, y, visibility] coordinates
        board_size: Size of the board (e.g., 19)
        resolution: Image resolution

    Returns:
        True if all corners are visible and within bounds
    """
    max_idx = board_size - 1
    margin = 5  # Allow small margin outside screen

    # Get the 4 corner coordinates
    corners = [
        screen_coords[max_idx][0],  # top_left
        screen_coords[max_idx][max_idx],  # top_right
        screen_coords[0][0],  # bottom_left
        screen_coords[0][max_idx],  # bottom_right
    ]

    for x, y, visible in corners:
        # Check visibility flag (in front of camera and in frame)
        if visible < 0.5:
            return False
        # Check bounds with margin
        if x < -margin or x > resolution + margin:
            return False
        if y < -margin or y > resolution + margin:
            return False

    return True


def find_hdri_files(directory: str | Path | None) -> list[str]:
    """Find all HDRI files in a directory."""
    if directory is None:
        return []

    directory = Path(directory)
    if not directory.exists():
        print(f"Warning: HDRI directory not found: {directory}")
        return []

    hdri_files = []
    for ext in ["*.hdr", "*.exr", "*.HDR", "*.EXR"]:
        hdri_files.extend(str(p) for p in directory.glob(ext))

    if not hdri_files:
        print(f"Warning: No .hdr or .exr files found in {directory}")

    return sorted(hdri_files)


def main():
    args = parse_args()

    # Set up paths
    output_dir = PROJECT_ROOT / args.output_dir
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Configure board generation
    board_config = BoardGeneratorConfig(
        board_size=args.board_size,
        min_stones=args.min_stones,
        max_stones=args.max_stones,
    )

    # Configure base render style
    base_style = RenderStyle(
        resolution=(args.resolution, args.resolution),
        engine=args.engine,
        samples=32 if args.engine == "BLENDER_EEVEE" else 64,
    )

    # Find HDRI files
    hdri_dir = Path(args.hdri_dir) if args.hdri_dir else None
    if hdri_dir and not hdri_dir.is_absolute():
        hdri_dir = PROJECT_ROOT / hdri_dir
    hdri_files = find_hdri_files(hdri_dir)

    # Configure style ranges with HDRIs
    style_ranges = StyleRanges(
        hdri_paths=hdri_files,
        hdri_probability=args.hdri_prob if hdri_files else 0.0,
    )

    # Create generator
    generator = DatasetGenerator(
        board_config=board_config,
        style_ranges=style_ranges,
        base_style=base_style,
        seed=args.seed,
    )

    print(f"Generating {args.num_samples} samples...")
    print(f"Output directory: {output_dir}")
    print(f"Board size: {args.board_size}x{args.board_size}")
    print(f"Stone range: {args.min_stones} - {args.max_stones or args.board_size**2}")
    print(f"Resolution: {args.resolution}x{args.resolution}")
    print(f"Engine: {args.engine}")
    if hdri_files:
        print(f"HDRIs: {len(hdri_files)} files (probability: {args.hdri_prob:.0%})")
    else:
        print("HDRIs: None (using solid backgrounds)")
    print()

    # Generate samples
    sample_idx = 0
    max_retries = 10
    total_retries = 0

    for board, style, metadata in generator.generate_samples(
        args.num_samples * 2, seed=args.seed  # Generate extra to account for retries
    ):
        if sample_idx >= args.num_samples:
            break

        image_path = images_dir / f"{sample_idx:06d}.png"
        label_path = labels_dir / f"{sample_idx:06d}.json"

        # Try rendering, re-generate if corners are off-screen
        for retry in range(max_retries):
            renderer = GoBoardRenderer(board, style)
            screen_coords = renderer.render_with_labels(image_path)

            if corners_visible(screen_coords, args.board_size, args.resolution):
                break

            # Corners off-screen, generate new style and try again
            if retry < max_retries - 1:
                style = generator.random_style()
                total_retries += 1
        else:
            # Max retries reached, use last render anyway
            print(
                f"  Warning: Could not get all corners on screen after {max_retries} retries"
            )

        # Save label
        save_label(label_path, board, style, screen_coords)

        # Progress
        stone_count = metadata["stone_count"]
        total_stones = stone_count["black"] + stone_count["white"]
        retry_info = f" (retried {retry}x)" if retry > 0 else ""
        print(
            f"[{sample_idx + 1}/{args.num_samples}] "
            f"Generated {image_path.name} "
            f"({total_stones} stones: {stone_count['black']}B/{stone_count['white']}W)"
            f"{retry_info}"
        )

        sample_idx += 1

    if total_retries > 0:
        print(f"\nTotal retries due to off-screen corners: {total_retries}")

    # Save dataset metadata
    config = {
        "board_size": args.board_size,
        "min_stones": args.min_stones,
        "max_stones": args.max_stones or args.board_size**2,
        "resolution": [args.resolution, args.resolution],
        "engine": args.engine,
        "seed": args.seed,
    }
    save_metadata(output_dir / "metadata.json", args.num_samples, config)

    print()
    print(f"Dataset generation complete!")
    print(f"  Images: {images_dir}")
    print(f"  Labels: {labels_dir}")
    print(f"  Metadata: {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
