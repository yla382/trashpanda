"""The banner of `trash-panda chat`: TRASH-PANDA in block letters, five rows tall and 65 columns wide."""

from __future__ import annotations

from typing import List

from rich.text import Text

CLAY = "#c96442"
LIGHT = "#e6e6e1"
DIM = "#6b6d73"
TAGLINE = "run models bigger than your GPU"

_FONT = {
    "T": ["█████", "  █  ", "  █  ", "  █  ", "  █  "],
    "R": ["████ ", "█   █", "████ ", "█  █ ", "█   █"],
    "A": [" ███ ", "█   █", "█████", "█   █", "█   █"],
    "S": [" ████", "█    ", " ███ ", "    █", "████ "],
    "H": ["█   █", "█   █", "█████", "█   █", "█   █"],
    "-": ["     ", "     ", " ███ ", "     ", "     "],
    "P": ["████ ", "█   █", "████ ", "█    ", "█    "],
    "N": ["█   █", "██  █", "█ █ █", "█  ██", "█   █"],
    "D": ["████ ", "█   █", "█   █", "█   █", "████ "],
}
HEIGHT = 5


def _word(word: str, row: int) -> str:
    return " ".join(_FONT[c][row] for c in word)


ROWS = [(_word("TRASH", i), _word("-", i), _word("PANDA", i)) for i in range(HEIGHT)]
WIDTH = len(" ".join(ROWS[0]))                       # 65


def banner_lines(width: int, version: str) -> List[Text]:
    """The lines to print for a terminal `width` columns wide: the block letters, or a plain name when they do not fit.
    TRASH is in the clay color, the hyphen dim and PANDA light; a dim line with the tagline and the version follows."""
    lines: List[Text] = []
    if width >= WIDTH:
        for trash, dash, panda in ROWS:
            line = Text(trash, style=CLAY)
            line.append(" " + dash + " ", style=DIM)
            line.append(panda, style=LIGHT)
            lines.append(line)
    else:
        lines.append(Text("trash-panda", style=f"bold {CLAY}"))
    lines.append(Text(f"{TAGLINE} · v{version}", style=DIM))
    return lines
