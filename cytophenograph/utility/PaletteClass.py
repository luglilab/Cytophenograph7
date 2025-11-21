# =============================================================================
# Color Palettes for Single-Cell Visualization
# =============================================================================
# --- 16-color base palette (distinct neighboring colors) ---------------------

sc_color_16 = ["#5470c6",
               "#91cc75",
               "#fac858",
               "#ee6666",
               "#9a60b4",
               "#73c0de",
               "#3ba272",
               "#fc8452",
               "#27727b",
               "#ea7ccc",
               "#d7504b",
               "#e87c25",
               "#b5c334",
               "#fe8463",
               "#26c0c0",
               "#f4e001"]

# --- 28-color base palette (distinct neighboring colors) ---------------------

sc_color_28 = [
    "#08519c",  # Blue 1
    "#ff7f0e",  # Orange 1
    "#1f6836",  # Green 1
    "#514888",  # Purple 1
    "#b30000",  # Red 1
    "#5a3730",  # Brown 1
    "#d638a6",  # Pink 1
    "#595959",  # Grey 1
    "#7c7c16",  # Olive Green
    "#77e398",  # Light Green
    "#3182bd",  # Blue 2
    "#9e3a09",  # Orange 2
    "#31a354",  # Green 2
    "#756bb1",  # Purple 2
    "#ff0000",  # Red 2
    "#8c564b",  # Brown 2
    "#e377c2",  # Pink 2
    "#808080",  # Grey 2
    "#bcbd22",  # Yellow-Green
    "#85b5d3",  # Blue 3
    "#ffa85b",  # Orange 3
    "#55cc79",
    "#a49dcb",
    "#ff4d4d",
    "#b37c71",
    "#f0b6de",
    "#a6a6a6",
    "#dedf4d"]

# --- 102-color base palette (distinct neighboring colors) ---------------------

sc_color_102 = [
    "#FFFF00", "#1CE6FF", "#FF34FF", "#FF4A46", "#008941", "#006FA6",
    "#A30059", "#FFDBE5", "#7A4900", "#0000A6", "#63FFAC", "#B79762",
    "#004D43", "#8FB0FF", "#997D87", "#5A0007", "#809693", "#6A3A4C",
    "#1B4400", "#4FC601", "#3B5DFF", "#4A3B53", "#FF2F80", "#61615A",
    "#BA0900", "#6B7900", "#00C2A0", "#FFAA92", "#FF90C9", "#B903AA",
    "#D16100", "#DDEFFF", "#000035", "#7B4F4B", "#A1C299", "#300018",
    "#0AA6D8", "#013349", "#00846F", "#372101", "#FFB500", "#C2FFED",
    "#A079BF", "#CC0744", "#C0B9B2", "#C2FF99", "#001E09", "#00489C",
    "#6F0062", "#0CBD66", "#EEC3FF", "#456D75", "#B77B68", "#7A87A1",
    "#788D66", "#885578", "#FAD09F", "#FF8A9A", "#D157A0", "#BEC459",
    "#456648", "#0086ED", "#886F4C", "#34362D", "#B4A8BD", "#00A6AA",
    "#452C2C", "#636375", "#A3C8C9", "#FF913F", "#938A81", "#575329",
    "#00FECF", "#B05B6F", "#8CD0FF", "#3B9700", "#04F757", "#C8A1A1",
    "#1E6E00", "#7900D7", "#A77500", "#6367A9", "#A05837", "#6B002C",
    "#772600", "#D790FF", "#9B9700", "#549E79", "#FFF69F", "#201625",
    "#72418F", "#BC23FF", "#99ADC0", "#3A2465", "#922329", "#5B4534",
    "#FDE8DC", "#404E55", "#0089A3", "#CB7E98", "#A4E804", "#324E72"
]

# =============================================================================
# End of Palette Definitions
# =============================================================================

def _categorical_palette(self, n, *, kind="feature"):
    """
    Return a list of n colors for categorical variables.

    Parameters
    ----------
    n : int
        Number of distinct categories.
    kind : {'feature', 'cluster'}
        Use 'cluster' for cluster labels, 'feature' for other obs fields.
    Palette resolution
    ------------------
    1. If user provided palette hook (`feature_palette` / `cluster_palette`):
       - list/array: truncated / repeated to length n
       - callable: pal(n) -> list of n colors
    2. Otherwise, fallback to:
       - sc_color_16  if n <= 16
       - sc_color_28  if 16 < n <= 28
       - sc_color_102 if 28 < n <= 102
       - repeat sc_color_102 if n > 102
    """
    # 1) user-provided palette hooks
    if kind == "cluster" and self.cluster_palette is not None:
        return self._resolve_palette(self.cluster_palette, n)
    if kind == "feature" and self.feature_palette is not None:
        return self._resolve_palette(self.feature_palette, n)
    # 2) fallback logic using your three palettes
    if n <= len(sc_color_16):
        base = sc_color_16
    elif n <= len(sc_color_28):
        base = sc_color_28
    elif n <= len(sc_color_102):
        base = sc_color_102
    else:
        # more categories than we have colors for: repeat the 102-color palette
        return self._resolve_palette(sc_color_102, n)
    # just take the first n colors from the chosen base palette
    return list(base[:n])

import numpy as np
@staticmethod
def _resolve_palette(pal, n):
    """
    Turn `pal` into a list of length n.

    pal can be:
        - list/tuple/np.ndarray of colors
        - a callable: pal(n) -> list of colors
    """
    if callable(pal):
        return list(pal(n))
    pal = np.asarray(pal)
    if len(pal) < n:
        reps = int(np.ceil(n / len(pal)))
        pal = np.tile(pal, reps)
    return list(pal[:n])