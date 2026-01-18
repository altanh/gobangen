"""Go board representation."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator


class Stone(Enum):
    """Represents the state of a board intersection."""

    EMPTY = 0
    BLACK = 1
    WHITE = 2


@dataclass
class Position:
    """A position on the board using 0-indexed coordinates."""

    x: int  # Column (0-18, left to right)
    y: int  # Row (0-18, bottom to top)

    def __hash__(self):
        return hash((self.x, self.y))

    def __eq__(self, other):
        if isinstance(other, Position):
            return self.x == other.x and self.y == other.y
        return False


@dataclass
class GoBoard:
    """
    Represents a 19x19 Go board with stone positions.

    The board uses a coordinate system where:
    - x: 0-18 (columns, left to right, typically labeled A-T skipping I)
    - y: 0-18 (rows, bottom to top, typically labeled 1-19)

    This class only holds state - rendering is handled separately.
    """

    size: int = 19
    _stones: dict[Position, Stone] = field(default_factory=dict)

    def __post_init__(self):
        if self.size < 1 or self.size > 19:
            raise ValueError(f"Board size must be between 1 and 19, got {self.size}")

    def _validate_position(self, pos: Position) -> None:
        """Raise ValueError if position is out of bounds."""
        if not (0 <= pos.x < self.size and 0 <= pos.y < self.size):
            raise ValueError(
                f"Position ({pos.x}, {pos.y}) is out of bounds for {self.size}x{self.size} board"
            )

    def get(self, pos: Position) -> Stone:
        """Get the stone at a position (returns EMPTY if no stone)."""
        self._validate_position(pos)
        return self._stones.get(pos, Stone.EMPTY)

    def place(self, pos: Position, stone: Stone) -> None:
        """Place a stone at a position."""
        self._validate_position(pos)
        if stone == Stone.EMPTY:
            self._stones.pop(pos, None)
        else:
            self._stones[pos] = stone

    def remove(self, pos: Position) -> None:
        """Remove a stone from a position."""
        self._validate_position(pos)
        self._stones.pop(pos, None)

    def clear(self) -> None:
        """Remove all stones from the board."""
        self._stones.clear()

    def stones(self) -> Iterator[tuple[Position, Stone]]:
        """Iterate over all placed stones (excludes empty positions)."""
        yield from self._stones.items()

    def black_stones(self) -> Iterator[Position]:
        """Iterate over positions with black stones."""
        for pos, stone in self._stones.items():
            if stone == Stone.BLACK:
                yield pos

    def white_stones(self) -> Iterator[Position]:
        """Iterate over positions with white stones."""
        for pos, stone in self._stones.items():
            if stone == Stone.WHITE:
                yield pos

    def star_points(self) -> list[Position]:
        """Get the star point (hoshi) positions for this board size."""
        if self.size == 19:
            coords = [3, 9, 15]
            return [Position(x, y) for x in coords for y in coords]
        elif self.size == 13:
            return [
                Position(3, 3),
                Position(3, 9),
                Position(9, 3),
                Position(9, 9),
                Position(6, 6),
            ]
        elif self.size == 9:
            return [
                Position(2, 2),
                Position(2, 6),
                Position(6, 2),
                Position(6, 6),
                Position(4, 4),
            ]
        return []

    def copy(self) -> "GoBoard":
        """Create a copy of the board."""
        new_board = GoBoard(size=self.size)
        new_board._stones = self._stones.copy()
        return new_board

    def to_grid(self) -> list[list[int]]:
        """
        Convert board to a 2D grid of integers.

        Returns:
            2D list where grid[y][x] is:
            - 0: empty
            - 1: black stone
            - 2: white stone

        The grid is indexed [row][col] where row 0 is the bottom of the board.
        """
        grid = [[0 for _ in range(self.size)] for _ in range(self.size)]
        for pos, stone in self._stones.items():
            grid[pos.y][pos.x] = stone.value
        return grid

    def stone_counts(self) -> dict[str, int]:
        """Return count of black and white stones."""
        black = sum(1 for _, s in self._stones.items() if s == Stone.BLACK)
        white = sum(1 for _, s in self._stones.items() if s == Stone.WHITE)
        return {"black": black, "white": white}

    def __str__(self) -> str:
        """Simple text representation of the board."""
        lines = []
        for y in range(self.size - 1, -1, -1):
            row = []
            for x in range(self.size):
                stone = self.get(Position(x, y))
                if stone == Stone.BLACK:
                    row.append("●")
                elif stone == Stone.WHITE:
                    row.append("○")
                else:
                    row.append("·")
            lines.append(" ".join(row))
        return "\n".join(lines)

    @classmethod
    def from_dict(cls, data: dict) -> "GoBoard":
        """
        Create a board from a dictionary (e.g., loaded from JSON).

        Expected format:
            {"size": 19, "stones": [{"x": 3, "y": 3, "color": "black"}, ...]}
        """
        board = cls(size=data.get("size", 19))
        for stone_data in data.get("stones", []):
            pos = Position(stone_data["x"], stone_data["y"])
            stone = Stone.BLACK if stone_data["color"] == "black" else Stone.WHITE
            board.place(pos, stone)
        return board

    @classmethod
    def from_strings(cls, rows: list[str], size: int = 19) -> "GoBoard":
        """
        Create a board from a list of strings.

        Each string represents a row (top to bottom).
        Use 'B' or 'X' for black, 'W' or 'O' for white, '.' for empty.

        Example:
            board = GoBoard.from_strings([
                ". . . . .",
                ". B W . .",
                ". W B . .",
                ". . . . .",
                ". . . . .",
            ], size=5)
        """
        board = cls(size=size)
        for y, row in enumerate(reversed(rows)):
            chars = row.replace(" ", "")
            for x, char in enumerate(chars):
                if char in ("B", "X", "●"):
                    board.place(Position(x, y), Stone.BLACK)
                elif char in ("W", "O", "○"):
                    board.place(Position(x, y), Stone.WHITE)
        return board
