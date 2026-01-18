# Gobangen

Blender-based Go board renderer. Generates realistic 3D renders of Go board positions with configurable styles.

## Requirements

- Python 3.10+
- Blender (installed via `brew install --cask blender`)

## Project Structure

```
gobangen/
├── gobangen/           # Main package
│   ├── board.py        # GoBoard, Position, Stone classes
│   ├── styles.py       # RenderStyle, BoardStyle, StoneStyle, etc.
│   └── renderer.py     # GoBoardRenderer (requires Blender)
├── scripts/
│   ├── render_board.py # Example render script
│   └── stress_test.py  # Batch rendering with varied styles
└── output/             # Rendered images
```

## Usage

### Creating a Board

```python
from gobangen import GoBoard, Position, Stone

board = GoBoard(size=19)
board.place(Position(3, 3), Stone.BLACK)
board.place(Position(15, 15), Stone.WHITE)
board.place(Position(9, 9), Stone.BLACK)  # tengen

# From dict (e.g., loaded from JSON)
board = GoBoard.from_dict({
    "size": 19,
    "stones": [
        {"x": 3, "y": 3, "color": "black"},
        {"x": 15, "y": 15, "color": "white"}
    ]
})

# From ASCII
board = GoBoard.from_strings([
    ". . B . .",
    ". B W . .",
    ". W B W .",
    ". . W . .",
    ". . . . .",
], size=5)
```

### Rendering (must run inside Blender)

```python
from gobangen import GoBoard, Position, Stone, RenderStyle, GoBoardRenderer

board = GoBoard()
board.place(Position(3, 3), Stone.BLACK)

renderer = GoBoardRenderer(board, RenderStyle.default())
renderer.render("output/board.png")
```

Run via Blender:
```bash
blender --background --python scripts/render_board.py
```

### Style Customization

```python
from gobangen import RenderStyle, BoardStyle, StoneStyle, CameraStyle, LightingStyle, Color

style = RenderStyle(
    board=BoardStyle(
        color=Color.from_hex("#D4A76A"),  # Wood color
        aspect_ratio=15/14,               # Traditional Go board ratio
    ),
    stones=StoneStyle(
        shape="biconvex",        # "ellipsoid", "sphere", "flat", "biconvex"
        radius=0.502,            # Nearly touching when adjacent
        jiggle=0.06,             # Random position offset (0 = perfect grid)
        jiggle_seed=42,          # For reproducibility
    ),
    lighting=LightingStyle(
        type="dramatic",         # "three_point" or "dramatic"
        key_light_energy=5000,
    ),
    camera=CameraStyle(
        elevation=50.0,          # Degrees above horizon
        azimuth=-45.0,           # Rotation around board
    ),
    resolution=(1024, 1024),
    engine="BLENDER_EEVEE",      # Fast; use "CYCLES" for higher quality
)
```

### Preset Styles

```python
RenderStyle.default()   # Standard wooden board
RenderStyle.minimal()   # Clean, top-down orthographic
RenderStyle.dramatic()  # Dark mood lighting
```

## Key Classes

| Class | Description |
|-------|-------------|
| `GoBoard` | Board state with stone positions |
| `Position` | 0-indexed (x, y) coordinate |
| `Stone` | Enum: `EMPTY`, `BLACK`, `WHITE` |
| `RenderStyle` | Complete render configuration |
| `GoBoardRenderer` | Creates Blender scene and renders |

## Board Coordinate System

- `x`: 0-18, columns left to right
- `y`: 0-18, rows bottom to top
- Origin (0,0) is bottom-left corner

## Stone Collision Handling

Stones have random jiggle but are guaranteed not to overlap. The renderer uses iterative collision resolution to push overlapping stones apart while allowing them to touch.
