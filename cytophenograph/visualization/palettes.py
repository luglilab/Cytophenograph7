"""Utility helpers to provide consistent color palettes across visual modules."""
from __future__ import annotations

from itertools import cycle, islice
from typing import Iterable, List, Sequence

from ..utility.PaletteClass import cet_g_bw, sc_color

DEFAULT_EXTENDED = cet_g_bw
DEFAULT_BASE = sc_color


def _cycle_palette(base: Sequence[str], n: int) -> List[str]:
    """Repeat *base* colors until *n* colors are produced."""
    return list(islice(cycle(base), n))


def get_nominal_palette(n: int) -> List[str]:
    """Return a list of *n* categorical colors as hex strings."""
    if n <= len(DEFAULT_BASE):
        return list(DEFAULT_BASE[:n])
    if n <= len(DEFAULT_EXTENDED):
        return list(DEFAULT_EXTENDED[:n])
    return _cycle_palette(DEFAULT_EXTENDED, n)


def get_branch_palette(n: int) -> List[str]:
    """Return a palette appropriate for branch/edge colouring."""
    return get_nominal_palette(n)


def build_palette_mapping(categories: Iterable) -> dict:
    """Create a mapping from category values to consistent colors."""
    categories_list = list(categories)
    palette = get_nominal_palette(len(categories_list))
    return {str(cat): palette[idx] for idx, cat in enumerate(categories_list)}


__all__ = [
    "get_nominal_palette",
    "get_branch_palette",
    "build_palette_mapping",
]