import os
import scanpy as sc
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import marsilea as ma
import marsilea.plotter as mp
import scipy.sparse as sp
import re
from ..utility.PaletteClass import *

class VizClustering:
    # ---- small helper in case it's missing elsewhere ----
    def createdir(self, path: str):
        os.makedirs(path, exist_ok=True)

    def matrixplot(self):
        self.setup_matrixplot_directory()
        self.plot_matrixplot_feature("pheno_leiden", "matrixplot_mean_z_score")
    def setup_matrixplot_directory(self):
        self.matrixplot_folder = os.path.join(self.output_folder, "HEATMAP")
        os.makedirs(self.matrixplot_folder, exist_ok=True)
        sc.settings.figdir = self.matrixplot_folder
    def plot_matrixplot_feature(self, feature, file_prefix):
        # sc.pl.matrixplot(
        #     sc.pp.scale(self.adata, max_value=6, copy=True, layer="raw_value"),
        #     list(self.adata.var_names), feature,
        #     dendrogram=True, vmin=-2, vmax=2, cmap="RdBu_r", layer="raw_value",
        #     show=False, swap_axes=False, use_raw=False, log=False,
        #     save=f"{file_prefix}.pdf"
        # )
        # sc.pl.matrixplot(
        #     sc.pp.scale(self.adata, max_value=6, copy=True, layer="raw_value"),
        #     list(self.adata.var_names), feature,
        #     dendrogram=True, vmin=-1, vmax=1, cmap="RdBu_r", layer="raw_value",
        #     show=False, swap_axes=False, use_raw=False, log=False,
        #     save=f"{file_prefix}.svg"
        # )
        # sc.pl.matrixplot(
        #     self.adata, list(self.adata.var_names), feature,
        #     dendrogram=True, cmap="Blues", standard_scale="var", layer="raw_value",
        #     colorbar_title="column scaled\nexpression", swap_axes=False, show=False,
        #     save=f"{file_prefix}_column_scaled_expression.pdf"
        # )
        M = self.compute_mfi_matrix(
            cluster_key=feature,
            layer="raw_value",
            use_raw=False,
            agg="mean",
            natural_sort=True,
            save_csv=None,
        )
        # ----------------------------------------------------------------------
        M_z = (M - M.mean(axis=0)) / M.std(axis=0, ddof=0)
        M_z_clipped = M_z.clip(lower=-2.0, upper=2.0).fillna(0)
        # ----------------------------------------------------------------------
        h = ma.Heatmap(
            M_z_clipped.values,
            linewidth=0.5,
            cmap="RdBu_r",
            vmin=-2.0,
            vmax=2.0,
            name="main",
            label_loc="center",
            label="Mean Expression\n       in group",
        )
        # ----------------------------------------------------------------------
        h.add_left(mp.Labels(M_z_clipped.index.astype(str)))
        h.add_dendrogram("left", method="complete", metric="correlation")
        h.add_dendrogram("top", method="complete", metric="correlation")
        # ----------------------------------------------------------------------
        h.add_bottom(mp.Labels(M_z_clipped.columns.astype(str)), pad=0.10)
        h.add_legends(box_padding=2, stack_size=4)
        # --- 7. render ------------------------------------------------------------
        h.render()
        # ----------------------------------------------------------------------
        outfile = os.path.join(self.matrixplot_folder, f"{file_prefix}.pdf")
        h.save(outfile,
               bbox_inches="tight")
        outfile = os.path.join(self.matrixplot_folder, f"{file_prefix}.svg")
        h.save(outfile,
               bbox_inches="tight")
        # ----------------------------------------------------------------------
        M_scaled = (M - M.min()) / (M.max() - M.min())
        M_scaled = M_scaled.fillna(0.0)
        # ----------------------------------------------------------------------
        h = ma.Heatmap(
            M_scaled.values,
            linewidth=0.5,
            cmap="Blues",
            vmin=0,
            vmax=1,
            name="main",
            label_loc="center",
            label="Column scaled\nexpression",
        )
        # ----------------------------------------------------------------------
        h.add_left(mp.Labels(M_scaled.index.astype(str)))
        h.add_dendrogram("left", method="average", metric="euclidean")
        h.add_dendrogram("top", method="average", metric="euclidean")
        # ----------------------------------------------------------------------
        h.add_bottom(mp.Labels(M_scaled.columns.astype(str)), pad=0.10)
        # ----------------------------------------------------------------------
        h.add_legends(box_padding=2, stack_size=4)
        # ----------------------------------------------------------------------
        h.render()
        # ----------------------------------------------------------------------
        outfile = os.path.join(self.matrixplot_folder, f"{file_prefix}_column_scaled_expression.pdf")
        h.save(outfile,
               bbox_inches="tight")

    def plot_frequency_combined(self):
        """
        Create stacked horizontal barplots (normalized proportions and raw counts)
        for each categorical feature in `adata.obs`, grouped by `groupby`.
        Colors are taken from `adata.uns[f"{feature}_colors"]` when available
        and mapped explicitly to the feature levels used in the plot.
        Output:
          <output_folder>/BARPLOT_FREQUENCY/<feature>/
            - pheno_leiden_by_<feature>_normalized.pdf
            - pheno_leiden_by_<feature>_rawcounts.pdf
        """
        if getattr(self, "runtime", None) == "UMAP":
            return

        # --- Config ---
        mpl.rcParams.update({"grid.linestyle": ""})
        dpi = getattr(self, "dpi", 300)
        groupby = "pheno_leiden"

        # --- Helpers ---
        def _ensure_category(series: pd.Series) -> pd.Series:
            if not pd.api.types.is_categorical_dtype(series):
                return series.astype("category")
            return series

        def _build_color_mapping(feature: str) -> dict:
            """
            Returns a dict {level: color} for the given feature.
            Prefers `adata.uns[f"{feature}_colors"]`. Accepts either:
              - list of colors aligned with `adata.obs[feature].cat.categories`
              - dict {level: color}
            Falls back to a Matplotlib palette if missing/mismatched.
            """
            levels = list(self.adata.obs[feature].cat.categories.astype(str))
            # 1) If user provided a dict mapping
            key = f"{feature}_colors"
            if key in self.adata.uns and isinstance(self.adata.uns[key], dict):
                mapping = {str(k): str(v) for k, v in self.adata.uns[key].items()}
            # 2) If user provided a list aligned to categories
            elif key in self.adata.uns and isinstance(self.adata.uns[key], (list, tuple)):
                raw_colors = list(self.adata.uns[key])
                if len(raw_colors) == len(levels):
                    mapping = {lvl: raw_colors[i] for i, lvl in enumerate(levels)}
                else:
                    # Length mismatch — try a best-effort zip; remaining levels will get a fallback
                    mapping = {lvl: raw_colors[i] for i, lvl in enumerate(levels) if i < len(raw_colors)}
            else:
                mapping = {}
            # 3) Fill any missing with a deterministic fallback palette
            if len(mapping) < len(levels):
                cmap = mpl.cm.get_cmap("tab20")
                for i, lvl in enumerate(levels):
                    if lvl not in mapping or not mapping[lvl]:
                        mapping[lvl] = mpl.colors.rgb2hex(cmap(i % cmap.N))
            return mapping

        def _colors_in_column_order(df_columns, mapping: dict):
            """
            Return a color list aligned to the exact order of df_columns (feature levels).
            """
            colors = []
            cmap = mpl.cm.get_cmap("tab20")
            for i, col in enumerate(df_columns.astype(str)):
                colors.append(mapping.get(col, mpl.colors.rgb2hex(cmap(i % cmap.N))))
            return colors

        # --- Setup output ---
        self.FREQUENCY_folder = os.path.join(self.output_folder, "BARPLOT_FREQUENCY")
        self.createdir(self.FREQUENCY_folder)
        # --- Basic checks ---
        if groupby not in self.adata.obs.columns:
            self.log.error(f"`{groupby}` not found in adata.obs.")
        self.adata.obs[groupby] = _ensure_category(self.adata.obs[groupby])
        # Choose features: respect self.feattoplot if provided; otherwise all obs columns except groupby
        all_features = [c for c in self.adata.obs.columns if c != groupby]
        features = [f for f in getattr(self, "feattoplot", []) if f in all_features] or all_features
        for feature in features:
            # Skip non-categorical/invalid cardinality
            if feature not in self.adata.obs.columns:
                continue

            self.adata.obs[feature] = _ensure_category(self.adata.obs[feature])
            n_unique = self.adata.obs[feature].nunique(dropna=True)
            if not (1 < n_unique < 25):
                # skip degenerate or too-high-cardinality features
                continue
            # Compute counts and proportions (columns are feature levels)
            counts = (
                self.adata.obs
                .groupby([groupby, feature])
                .size()
                .unstack(fill_value=0)
            )
            if counts.shape[1] == 0:
                continue
            row_sums = counts.sum(axis=1).replace(0, np.nan)
            proportions = counts.div(row_sums, axis=0).fillna(0)
            # Build color mapping aligned to the exact order of the DataFrame columns
            color_map = _build_color_mapping(feature)
            colors_for_plot = _colors_in_column_order(counts.columns, color_map)
            feature_folder = os.path.join(self.FREQUENCY_folder, feature)
            self.createdir(feature_folder)
            # ---- Normalized proportions ----
            try:
                cluster_labels = mp.Labels(list(proportions.index.astype(str)))
                sb_norm = mp.StackBar(
                    proportions.T,  # rows = feature levels, columns = groupby clusters
                    colors=colors_for_plot,  # aligned to proportions.T.index == counts.columns
                    width=0.8,
                    orient="h",
                    label="Cell proportion",
                    linewidth=0,
                    legend_kws=dict(title=feature),
                )
                cb_norm = ma.ClusterBoard(proportions.to_numpy(), width=3, height=3, margin=0.2)
                cb_norm.add_layer(sb_norm)
                cb_norm.add_left(cluster_labels, size=0.5, pad=0.2)
                cb_norm.add_dendrogram("left", add_meta=False, linewidth=1, size=0.6)
                cb_norm.add_legends()
                cb_norm.render()
                out1 = os.path.join(feature_folder, f"{groupby}_by_{feature}_normalized.pdf")
                plt.grid(False)
                plt.savefig(out1, bbox_inches="tight", dpi=dpi)
                out2 = os.path.join(feature_folder, f"{groupby}_by_{feature}_normalized.svg")
                plt.grid(False)
                plt.savefig(out2, bbox_inches="tight", dpi=dpi,format="svg")
                plt.close()
            except Exception:
                # Ensure we don't leak figures even on failure
                plt.close('all')
            # ---- Raw counts ----
            try:
                cluster_labels = mp.Labels(list(counts.index.astype(str)))
                sb_raw = mp.StackBar(
                    counts.T,
                    colors=colors_for_plot,
                    width=0.8,
                    orient="h",
                    label=f"{feature} count",
                    linewidth=0,
                    legend_kws=dict(title=feature),
                )
                cb_raw = ma.ClusterBoard(counts.to_numpy(), width=3, height=3, margin=0.2)
                cb_raw.add_layer(sb_raw)
                cb_raw.add_left(cluster_labels, size=0.5, pad=0.2)
                cb_raw.add_legends()
                cb_raw.render()
                out3 = os.path.join(feature_folder, f"{groupby}_by_{feature}_rawcounts.pdf")
                plt.grid(False)
                plt.savefig(out3, bbox_inches="tight", dpi=dpi)
                out4 = os.path.join(feature_folder, f"{groupby}_by_{feature}_rawcounts.svg")
                plt.grid(False)
                plt.savefig(out4, bbox_inches="tight", dpi=dpi, format="svg")
                plt.close()
            except Exception:
                plt.close('all')

    def compute_mfi_matrix(self,
            cluster_key: str = "pheno_leiden",
            layer: str | None = None,  # e.g. "raw", "scaled", etc. If None -> adata.X
            use_raw: bool = False,  # set True to use adata.raw
            agg: str = "mean",  # "mean" for MFI; you can pass "median" if desired
            natural_sort: bool = True,
            save_csv: str | None = None,
    ):
        """
        Compute MFI (aggregate expression) per cluster for all features in adata.var.

        Returns
        -------
        M : pd.DataFrame
            Rows = clusters, Columns = adata.var_names, values = aggregated expression (MFI).
        """
        if cluster_key not in self.adata.obs.columns:
            self.log.error(f"'{cluster_key}' not found in adata.obs")

        # --- choose matrix & feature names ---
        if use_raw:
            if self.adata.raw is None:
                self.log.error("use_raw=True but adata.raw is None.")
            X = self.adata.X
            var_names = self.adata.raw.var_names
        else:
            if layer is not None:
                if layer not in self.adata.layers:
                    self.log.error(f"Layer '{layer}' not found in adata.layers")
                X = self.adata.layers[layer]
            else:
                X = self.adata.X
            var_names = self.adata.var_names

        # to dense if sparse
        if sp.issparse(X):
            X = X.toarray()
        X = np.asarray(X, dtype=float)

        # build dataframe: cells × features
        df = pd.DataFrame(X, index=self.adata.obs_names, columns=var_names)
        df[cluster_key] = self.adata.obs[cluster_key].astype(str).values

        # aggregation per cluster
        if agg == "mean":
            M = df.groupby(cluster_key, sort=False)[var_names].mean()
        elif agg == "median":
            M = df.groupby(cluster_key, sort=False)[var_names].median()
        else:
            self.log.error("agg must be 'mean' or 'median'")
        if natural_sort:
            def _nkey(s: str):
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]
            M = M.loc[sorted(M.index.tolist(), key=_nkey)]
        if save_csv is not None:
            M.to_csv(save_csv, index=True)

        return M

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