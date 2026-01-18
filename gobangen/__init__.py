"""Gobangen - Go board rendering with Blender."""

from .board import GoBoard, Position, Stone
from .styles import (
    RenderStyle,
    BoardStyle,
    StoneStyle,
    LightingStyle,
    CameraStyle,
    Color,
)
from .dataset import (
    DatasetGenerator,
    BoardGeneratorConfig,
    StyleRanges,
    style_to_dict,
    save_label,
    save_metadata,
)

__all__ = [
    "GoBoard",
    "Position",
    "Stone",
    "RenderStyle",
    "BoardStyle",
    "StoneStyle",
    "LightingStyle",
    "CameraStyle",
    "Color",
    "DatasetGenerator",
    "BoardGeneratorConfig",
    "StyleRanges",
    "style_to_dict",
    "save_label",
    "save_metadata",
]

# GoBoardRenderer requires bpy (Blender Python) - only available inside Blender
try:
    from .renderer import GoBoardRenderer
    __all__.append("GoBoardRenderer")
except ImportError:
    pass
