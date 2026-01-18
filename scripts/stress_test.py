"""Stress test: generate and render random board positions with varied styles."""

import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gobangen import GoBoard, Position, Stone, RenderStyle, GoBoardRenderer
from gobangen.styles import BoardStyle, StoneStyle, LightingStyle, CameraStyle, Color


def generate_random_board(num_stones: int = None, size: int = 19) -> GoBoard:
    """Generate a random board with stones placed."""
    board = GoBoard(size=size)

    if num_stones is None:
        # Random number of stones (10-150 for realistic games)
        num_stones = random.randint(10, 150)

    # Generate random positions
    all_positions = [(x, y) for x in range(size) for y in range(size)]
    random.shuffle(all_positions)

    # Place stones alternating colors
    for i, (x, y) in enumerate(all_positions[:num_stones]):
        stone = Stone.BLACK if i % 2 == 0 else Stone.WHITE
        board.place(Position(x, y), stone)

    return board


def board_to_dict(board: GoBoard) -> dict:
    """Convert board to serializable dict."""
    stones = []
    for pos, stone in board.stones():
        stones.append({
            "x": pos.x,
            "y": pos.y,
            "color": "black" if stone == Stone.BLACK else "white"
        })
    return {
        "size": board.size,
        "stones": stones
    }


def random_color() -> Color:
    """Generate a random muted color."""
    # Use HSL-like approach for pleasing colors
    base = random.random()
    r = 0.3 + 0.5 * ((base + 0.0) % 1.0)
    g = 0.3 + 0.5 * ((base + 0.33) % 1.0)
    b = 0.3 + 0.5 * ((base + 0.66) % 1.0)
    return Color(r, g, b)


def generate_style_variations() -> list[tuple[str, RenderStyle]]:
    """Generate 3 different style variations."""
    variations = []

    # Variation 1: Classic warm wood, standard angle
    variations.append(("classic", RenderStyle(
        board=BoardStyle(
            color=Color.from_hex("#D4A76A"),
            roughness=0.35,
        ),
        stones=StoneStyle(
            shape="ellipsoid",
            jiggle=0.06,
            jiggle_seed=random.randint(0, 10000),
        ),
        lighting=LightingStyle(
            key_light_energy=3500,
            fill_light_energy=1800,
            background_color=Color.from_hex("#1A1A1A"),
        ),
        camera=CameraStyle(
            elevation=random.uniform(45, 65),
            azimuth=random.uniform(-60, 60),
        ),
    )))

    # Variation 2: Dark dramatic
    variations.append(("dramatic", RenderStyle(
        board=BoardStyle(
            color=Color.from_hex("#5D4037"),
            roughness=0.5,
        ),
        stones=StoneStyle(
            shape="biconvex",
            black_color=Color.from_hex("#0A0A0A"),
            white_color=Color.from_hex("#F0EDE8"),
            jiggle=0.05,
            jiggle_seed=random.randint(0, 10000),
        ),
        lighting=LightingStyle(
            type="dramatic",
            key_light_energy=6000,
            fill_light_energy=400,
            background_color=Color.from_hex("#050505"),
        ),
        camera=CameraStyle(
            elevation=random.uniform(35, 55),
            azimuth=random.uniform(-90, 90),
        ),
    )))

    # Variation 3: Bright, top-down-ish view
    variations.append(("overhead", RenderStyle(
        board=BoardStyle(
            color=Color.from_hex("#E8D4A8"),
            roughness=0.3,
            line_color=Color.from_hex("#2A2A2A"),
        ),
        stones=StoneStyle(
            shape="flat",
            black_color=Color.from_hex("#151515"),
            white_color=Color.from_hex("#FAFAFA"),
            black_roughness=0.4,
            white_roughness=0.25,
            jiggle=0.04,
            jiggle_seed=random.randint(0, 10000),
        ),
        lighting=LightingStyle(
            key_light_energy=4000,
            fill_light_energy=2500,
            rim_light_energy=1500,
            background_color=Color.from_hex("#303030"),
        ),
        camera=CameraStyle(
            elevation=random.uniform(70, 85),
            azimuth=random.uniform(-45, 45),
        ),
    )))

    return variations


def main():
    random.seed(42)  # For reproducibility

    output_dir = PROJECT_ROOT / "output" / "stress_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    num_boards = 10
    boards = []

    print(f"Generating {num_boards} random boards...")
    for i in range(num_boards):
        board = generate_random_board()
        boards.append(board)
        print(f"  Board {i}: {len(list(board.stones()))} stones")

    # Save board states
    board_states = [board_to_dict(b) for b in boards]
    states_file = output_dir / "board_states.json"
    with open(states_file, "w") as f:
        json.dump(board_states, f, indent=2)
    print(f"Saved board states to {states_file}")

    # Render each board with 3 style variations = 30 renders
    total_renders = num_boards * 3
    render_count = 0

    print(f"\nRendering {total_renders} images...")
    for board_idx, board in enumerate(boards):
        variations = generate_style_variations()

        for style_name, style in variations:
            render_count += 1
            output_path = output_dir / f"board_{board_idx:02d}_{style_name}.png"
            print(f"  [{render_count}/{total_renders}] {output_path.name}")

            renderer = GoBoardRenderer(board, style)
            renderer.render(output_path)

    print(f"\nDone! Rendered {render_count} images to {output_dir}")


if __name__ == "__main__":
    main()
