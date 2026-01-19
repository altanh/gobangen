"""Dataset generation for ML training data."""

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator

from .board import GoBoard, Position, Stone
from .styles import (
    RenderStyle,
    BoardStyle,
    StoneStyle,
    LightingStyle,
    CameraStyle,
    Color,
)


@dataclass
class StyleRanges:
    """Ranges for randomizing render styles."""

    # Camera ranges
    camera_elevation: tuple[float, float] = (35.0, 70.0)
    camera_azimuth: tuple[float, float] = (0.0, 360.0)
    camera_focal_length: tuple[float, float] = (
        35.0,
        50.0,
    )  # Narrower range for consistent framing

    # Lighting ranges
    lighting_types: list[str] = field(
        default_factory=lambda: ["three_point", "dramatic"]
    )
    key_light_energy: tuple[float, float] = (2000.0, 5000.0)
    fill_light_energy: tuple[float, float] = (500.0, 2000.0)

    # Board color ranges (wood tones in HSV-ish: hue around orange/yellow)
    board_colors: list[str] = field(
        default_factory=lambda: [
            "#DCB35C",  # Classic kaya
            "#D4A76A",  # Light wood
            "#C4975A",  # Medium wood
            "#8B4513",  # Dark wood (saddle brown)
            "#A0522D",  # Sienna
            "#CD853F",  # Peru
            "#DEB887",  # Burlywood
        ]
    )

    # Board geometry ranges
    board_border: tuple[float, float] = (0.5, 2.0)  # Margin around grid
    board_thickness: tuple[float, float] = (0.3, 3.0)  # Board thickness

    # Wood grain texture ranges
    wood_grain_probability: float = 0.8  # Probability of adding wood grain
    wood_grain_scale: tuple[float, float] = (0.8, 1.4)  # Grain pattern scale
    wood_grain_intensity: tuple[float, float] = (0.15, 0.7)  # Color variation intensity
    wood_grain_distortion: tuple[float, float] = (1.0, 4.0)  # Waviness of grain

    # Stone style ranges
    stone_jiggle: tuple[float, float] = (0.02, 0.2)
    stone_shapes: list[str] = field(default_factory=lambda: ["ellipsoid", "biconvex"])

    # Background colors (used when no HDRI)
    background_colors: list[str] = field(
        default_factory=lambda: [
            "#2A2A2A",  # Dark gray
            "#1A1A1A",  # Near black
            "#0A0A0A",  # Very dark
            "#3D3D3D",  # Medium dark
            "#4A4A4A",  # Lighter gray
        ]
    )

    # HDRI environment maps
    hdri_paths: list[str] = field(default_factory=list)  # Paths to .hdr/.exr files
    hdri_strength: tuple[float, float] = (
        0.5,
        1.2,
    )  # Environment intensity range (lower for contrast)
    hdri_rotation: tuple[float, float] = (0.0, 360.0)  # Random rotation range
    hdri_probability: float = 1.0  # Probability of using HDRI when available (0-1)


@dataclass
class BoardGeneratorConfig:
    """Configuration for random board generation."""

    board_size: int = 19
    min_stones: int = 0
    max_stones: int | None = None  # None = board_size^2 (full board)
    black_white_balance: tuple[float, float] = (0.4, 0.6)  # Black stone ratio range


class DatasetGenerator:
    """Generates ML training datasets from rendered Go boards."""

    def __init__(
        self,
        board_config: BoardGeneratorConfig | None = None,
        style_ranges: StyleRanges | None = None,
        base_style: RenderStyle | None = None,
        seed: int | None = None,
    ):
        self.board_config = board_config or BoardGeneratorConfig()
        self.style_ranges = style_ranges or StyleRanges()
        self.base_style = base_style or RenderStyle.default()

        if seed is not None:
            random.seed(seed)

    def random_board(self, seed: int | None = None) -> GoBoard:
        """Generate a random board position."""
        if seed is not None:
            random.seed(seed)

        config = self.board_config
        board = GoBoard(size=config.board_size)

        # Determine number of stones
        max_stones = config.max_stones
        if max_stones is None:
            max_stones = config.board_size * config.board_size

        num_stones = random.randint(config.min_stones, max_stones)

        if num_stones == 0:
            return board

        # Determine black/white split
        black_ratio = random.uniform(*config.black_white_balance)
        num_black = int(num_stones * black_ratio)
        num_white = num_stones - num_black

        # Generate all possible positions and shuffle
        all_positions = [
            Position(x, y)
            for x in range(config.board_size)
            for y in range(config.board_size)
        ]
        random.shuffle(all_positions)

        # Place stones
        for i, pos in enumerate(all_positions[:num_stones]):
            if i < num_black:
                board.place(pos, Stone.BLACK)
            else:
                board.place(pos, Stone.WHITE)

        return board

    def random_style(self, seed: int | None = None) -> RenderStyle:
        """Generate a randomized render style within configured ranges."""
        if seed is not None:
            random.seed(seed)

        sr = self.style_ranges
        base = self.base_style

        # Randomize camera
        camera = CameraStyle(
            view=base.camera.view,
            elevation=random.uniform(*sr.camera_elevation),
            azimuth=random.uniform(*sr.camera_azimuth),
            focal_length=random.uniform(*sr.camera_focal_length),
        )

        # Determine if we should use HDRI
        use_hdri = sr.hdri_paths and random.random() < sr.hdri_probability

        if use_hdri:
            # Use HDRI environment as primary light source
            hdri_path = random.choice(sr.hdri_paths)
            lighting = LightingStyle(
                type="hdri",  # HDRI-only lighting, no artificial lights
                hdri_path=hdri_path,
                hdri_strength=random.uniform(*sr.hdri_strength),
                hdri_rotation=random.uniform(*sr.hdri_rotation),
            )
        else:
            # Use solid background color
            lighting = LightingStyle(
                type=random.choice(sr.lighting_types),
                key_light_energy=random.uniform(*sr.key_light_energy),
                fill_light_energy=random.uniform(*sr.fill_light_energy),
                background_color=Color.from_hex(random.choice(sr.background_colors)),
            )

        # Randomize board
        use_wood_grain = random.random() < sr.wood_grain_probability
        board_style = BoardStyle(
            color=Color.from_hex(random.choice(sr.board_colors)),
            thickness=random.uniform(*sr.board_thickness),
            border=random.uniform(*sr.board_border),
            cell_size=base.board.cell_size,
            aspect_ratio=base.board.aspect_ratio,
            wood_grain=use_wood_grain,
            wood_grain_scale=(
                random.uniform(*sr.wood_grain_scale) if use_wood_grain else 0.5
            ),
            wood_grain_intensity=(
                random.uniform(*sr.wood_grain_intensity) if use_wood_grain else 0.3
            ),
            wood_grain_distortion=(
                random.uniform(*sr.wood_grain_distortion) if use_wood_grain else 2.0
            ),
        )

        # Randomize stones
        jiggle_seed = random.randint(0, 2**31 - 1)
        stone_style = StoneStyle(
            shape=random.choice(sr.stone_shapes),
            jiggle=random.uniform(*sr.stone_jiggle),
            jiggle_seed=jiggle_seed,
            radius=base.stones.radius,
            height=base.stones.height,
        )

        return RenderStyle(
            board=board_style,
            stones=stone_style,
            lighting=lighting,
            camera=camera,
            resolution=base.resolution,
            samples=base.samples,
            engine=base.engine,
        )

    def generate_samples(
        self, num_samples: int, seed: int | None = None
    ) -> Iterator[tuple[GoBoard, RenderStyle, dict]]:
        """
        Generate board/style pairs for rendering.

        Yields:
            Tuples of (board, style, metadata) for each sample.
        """
        if seed is not None:
            random.seed(seed)

        for i in range(num_samples):
            board = self.random_board()
            style = self.random_style()

            metadata = {
                "sample_index": i,
                "board_size": board.size,
                "stone_count": board.stone_counts(),
            }

            yield board, style, metadata


def style_to_dict(style: RenderStyle) -> dict:
    """Convert RenderStyle to a JSON-serializable dictionary."""
    lighting_dict = {
        "type": style.lighting.type,
        "key_light_energy": style.lighting.key_light_energy,
        "fill_light_energy": style.lighting.fill_light_energy,
        "background_color": _color_to_hex(style.lighting.background_color),
    }

    # Include HDRI info if present
    if style.lighting.hdri_path:
        lighting_dict["hdri_path"] = style.lighting.hdri_path
        lighting_dict["hdri_strength"] = style.lighting.hdri_strength
        lighting_dict["hdri_rotation"] = style.lighting.hdri_rotation

    return {
        "camera": {
            "view": style.camera.view,
            "elevation": style.camera.elevation,
            "azimuth": style.camera.azimuth,
            "focal_length": style.camera.focal_length,
        },
        "lighting": lighting_dict,
        "board": {
            "color": _color_to_hex(style.board.color),
            "thickness": style.board.thickness,
            "border": style.board.border,
            "wood_grain": style.board.wood_grain,
            "wood_grain_scale": style.board.wood_grain_scale,
            "wood_grain_intensity": style.board.wood_grain_intensity,
            "wood_grain_distortion": style.board.wood_grain_distortion,
        },
        "stones": {
            "shape": style.stones.shape,
            "jiggle": style.stones.jiggle,
            "jiggle_seed": style.stones.jiggle_seed,
        },
        "resolution": list(style.resolution),
        "engine": style.engine,
    }


def _color_to_hex(color: Color) -> str:
    """Convert Color to hex string."""
    r = int(color.r * 255)
    g = int(color.g * 255)
    b = int(color.b * 255)
    return f"#{r:02X}{g:02X}{b:02X}"


def extract_grid_corners(
    screen_coords: list[list[list[float]]], board_size: int = 19
) -> dict[str, list[float]]:
    """Extract the 4 corner coordinates from the full grid coordinates.

    Args:
        screen_coords: Full 19x19 grid of [x, y, visibility] coordinates.
                       Indexed as screen_coords[y][x] where y=0 is bottom row.
        board_size: Size of the board (default 19).

    Returns:
        Dictionary with corner coordinates:
        - top_left: (x=0, y=18) - top-left intersection
        - top_right: (x=18, y=18) - top-right intersection
        - bottom_left: (x=0, y=0) - bottom-left intersection
        - bottom_right: (x=18, y=0) - bottom-right intersection
    """
    max_idx = board_size - 1
    return {
        "top_left": screen_coords[max_idx][0][:2],  # (x=0, y=18)
        "top_right": screen_coords[max_idx][max_idx][:2],  # (x=18, y=18)
        "bottom_left": screen_coords[0][0][:2],  # (x=0, y=0)
        "bottom_right": screen_coords[0][max_idx][:2],  # (x=18, y=0)
    }


def save_label(
    path: Path,
    board: GoBoard,
    style: RenderStyle,
    screen_coords: list[list[list[float]]] | None = None,
) -> None:
    """Save label data to JSON file."""
    label = {
        "board_size": board.size,
        "grid_state": board.to_grid(),
        "stone_count": board.stone_counts(),
        "style": style_to_dict(style),
    }

    if screen_coords is not None:
        label["screen_coords"] = screen_coords
        # Extract and save grid corners for corner detection model
        label["grid_corners"] = extract_grid_corners(screen_coords, board.size)

    with open(path, "w") as f:
        json.dump(label, f, indent=2)


def save_metadata(path: Path, num_samples: int, config: dict) -> None:
    """Save dataset metadata."""
    metadata = {
        "num_samples": num_samples,
        "config": config,
    }
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
