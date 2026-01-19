"""Rendering style configuration for Go boards."""

from dataclasses import dataclass, field


@dataclass
class Color:
    """RGB color with values 0-1."""

    r: float
    g: float
    b: float
    a: float = 1.0

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.r, self.g, self.b, self.a)

    @classmethod
    def from_hex(cls, hex_str: str) -> "Color":
        """Create color from hex string (e.g., '#D4A76A' or 'D4A76A')."""
        hex_str = hex_str.lstrip("#")
        r = int(hex_str[0:2], 16) / 255
        g = int(hex_str[2:4], 16) / 255
        b = int(hex_str[4:6], 16) / 255
        return cls(r, g, b)


@dataclass
class BoardStyle:
    """Visual style for the Go board."""

    # Board dimensions
    thickness: float = 0.3  # Board thickness in Blender units
    border: float = 0.8  # Extra space around the grid (margin)
    cell_size: float = 1.0  # Distance between grid lines (x direction)
    aspect_ratio: float = 15 / 14  # Traditional Go board is 15:14 (y:x)

    # Board surface
    color: Color = field(
        default_factory=lambda: Color.from_hex("#DCB35C")
    )  # Wood base color
    roughness: float = 0.4

    # Wood grain texture
    wood_grain: bool = True  # Whether to add wood grain texture
    wood_grain_scale: float = 0.5  # Scale of the grain pattern (smaller = finer grain)
    wood_grain_intensity: float = 0.3  # Intensity of color variation (0-1)
    wood_grain_distortion: float = 2.0  # How wavy the grain is

    # Grid lines
    line_color: Color = field(default_factory=lambda: Color.from_hex("#0A0A0A"))
    line_width: float = 0.03

    # Star points (hoshi)
    star_point_radius: float = 0.10
    star_point_color: Color = field(default_factory=lambda: Color.from_hex("#0A0A0A"))


@dataclass
class StoneStyle:
    """Visual style for stones."""

    # Geometry
    radius: float = 0.502  # Stone radius (relative to cell_size)
    height: float = 0.3  # Stone height/thickness
    segments: int = 32  # Smoothness of the stone mesh

    # Shape variations
    shape: str = "ellipsoid"  # "ellipsoid", "sphere", "flat", "biconvex"
    bevel: float = 0.1  # Edge bevel amount for flat stones

    # Position jiggle (random offset from perfect grid placement)
    jiggle: float = 0.06  # Max random offset as fraction of cell_size
    jiggle_seed: int | None = None  # Random seed for reproducibility (None = random)

    # Black stone material
    black_color: Color = field(default_factory=lambda: Color.from_hex("#0D0D0D"))
    black_roughness: float = 0.3
    black_metallic: float = 0.0

    # White stone material
    white_color: Color = field(default_factory=lambda: Color.from_hex("#F5F5F0"))
    white_roughness: float = 0.2
    white_metallic: float = 0.0
    white_subsurface: float = 0.1  # Slight translucency for white stones


@dataclass
class LightingStyle:
    """Lighting configuration."""

    type: str = "three_point"  # "three_point", "studio", "natural", "dramatic", "hdri"

    key_light_energy: float = 3000
    key_light_angle: float = 45  # Degrees from front
    key_light_elevation: float = 60  # Degrees above horizon

    fill_light_energy: float = 1500
    rim_light_energy: float = 2000

    ambient_strength: float = 0.3

    background_color: Color = field(default_factory=lambda: Color.from_hex("#2A2A2A"))

    # HDRI environment map settings
    hdri_path: str | None = None  # Path to .hdr or .exr file
    hdri_strength: float = 1.0  # Environment light intensity
    hdri_rotation: float = 0.0  # Rotation in degrees (0-360)


@dataclass
class CameraStyle:
    """Camera configuration."""

    view: str = "perspective"  # "perspective", "orthographic", "top_down"

    distance: float = 25.0  # Distance from board center
    elevation: float = 55.0  # Angle above horizon (degrees)
    azimuth: float = -30.0  # Rotation around board (degrees)

    focal_length: float = 50  # mm (for perspective)
    ortho_scale: float = 25  # Scale for orthographic


@dataclass
class RenderStyle:
    """Complete rendering style configuration."""

    board: BoardStyle = field(default_factory=BoardStyle)
    stones: StoneStyle = field(default_factory=StoneStyle)
    lighting: LightingStyle = field(default_factory=LightingStyle)
    camera: CameraStyle = field(default_factory=CameraStyle)

    # Render settings
    resolution: tuple[int, int] = (1024, 1024)
    samples: int = 64
    engine: str = "BLENDER_EEVEE"  # "BLENDER_EEVEE" or "CYCLES"

    @classmethod
    def default(cls) -> "RenderStyle":
        """Standard wooden board with classic stones."""
        return cls()

    @classmethod
    def minimal(cls) -> "RenderStyle":
        """Clean, minimal aesthetic."""
        return cls(
            board=BoardStyle(
                color=Color.from_hex("#E8E0D0"),
                line_color=Color.from_hex("#404040"),
            ),
            lighting=LightingStyle(
                background_color=Color.from_hex("#FFFFFF"),
            ),
            camera=CameraStyle(
                view="orthographic",
                elevation=90.0,  # Top-down
            ),
        )

    @classmethod
    def dramatic(cls) -> "RenderStyle":
        """Dark, dramatic lighting."""
        return cls(
            board=BoardStyle(
                color=Color.from_hex("#8B4513"),  # Darker wood
                roughness=0.5,
            ),
            lighting=LightingStyle(
                type="dramatic",
                key_light_energy=5000,
                fill_light_energy=500,
                background_color=Color.from_hex("#0A0A0A"),
            ),
            camera=CameraStyle(
                elevation=50.0,
                azimuth=-45.0,
            ),
        )
