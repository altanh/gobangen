"""Example script to render a Go board with stones."""

import sys
from pathlib import Path

# Add project root to path so gobangen package is importable
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gobangen import GoBoard, Position, Stone, RenderStyle, GoBoardRenderer


def create_sample_game() -> GoBoard:
    """Create a board with some stones for demonstration."""
    board = GoBoard()

    # A simple joseki pattern in the corner
    black_moves = [
        (3, 3),
        (16, 3),
        (3, 15),  # Corner stones
        (5, 3),
        (3, 5),  # Extension
        (9, 9),  # Tengen
    ]

    white_moves = [
        (15, 15),
        (15, 3),
        (3, 9),  # White responses
        (5, 15),
        (9, 3),
    ]

    for x, y in black_moves:
        board.place(Position(x, y), Stone.BLACK)

    for x, y in white_moves:
        board.place(Position(x, y), Stone.WHITE)

    return board


def main():
    script_dir = Path(__file__).parent.parent
    output_dir = script_dir / "output"

    board = create_sample_game()

    # Render with default style (EEVEE - fast)
    print("Rendering with default style...")
    renderer = GoBoardRenderer(board, RenderStyle.default())
    renderer.render(output_dir / "board.png")

    print(f"Done! Output: {output_dir / 'board.png'}")


if __name__ == "__main__":
    main()
