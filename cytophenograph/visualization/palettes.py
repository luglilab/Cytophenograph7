"""Utility helpers to provide consistent color palettes across visual modules."""
from __future__ import annotations

from itertools import cycle, islice
from typing import Hashable, Iterable, List, Sequence

from ..utility.PaletteClass import sc_color_16, sc_color_28, sc_color_102

# Base palette tiers
DEFAULT_BASE_16 = sc_color_16
DEFAULT_BASE_28 = sc_color_28
DEFAULT_BASE_102 = sc_color_102


def _cycle_palette(base: Sequence[str], n: int) -> List[str]:
    """Repeat *base* colors until *n* colors are produced."""
    return list(islice(cycle(base), n))


def get_nominal_palette(n: int) -> List[str]:
    """
    Return a list of *n* categorical colors as hex strings.

    Rules
    -----
    - n <= 16        → use sc_color_16
    - 16 < n <= 28   → use sc_color_28
    - 28 < n <= 102  → use sc_color_102
    - n > 102        → repeat sc_color_102 until length n
    """
    if n <= len(DEFAULT_BASE_16):
        base = DEFAULT_BASE_16
    elif n <= len(DEFAULT_BASE_28):
        base = DEFAULT_BASE_28
    elif n <= len(DEFAULT_BASE_102):
        base = DEFAULT_BASE_102
    else:
        # more categories than we have distinct colors for: repeat the 102-color palette
        return _cycle_palette(DEFAULT_BASE_102, n)

    return list(base[:n])


def get_branch_palette(n: int) -> List[str]:
    """Return a palette appropriate for branch/edge colouring."""
    return get_nominal_palette(n)


def build_palette_mapping(categories: Iterable[Hashable]) -> dict[Hashable, str]:
    """
    Create a mapping from category values to consistent colors.

    The order of `categories` is preserved (first occurrence wins).
    """
    # preserve order and remove duplicates
    seen = {}
    for cat in categories:
        if cat not in seen:
            seen[cat] = None
    categories_list = list(seen.keys())

    palette = get_nominal_palette(len(categories_list))
    return {cat: palette[idx] for idx, cat in enumerate(categories_list)}


__all__ = [
    "get_nominal_palette",
    "get_branch_palette",
    "build_palette_mapping",
]
