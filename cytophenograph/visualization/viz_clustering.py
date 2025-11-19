import os
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import marsilea as ma
import marsilea.plotter as mp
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
        sc.pl.matrixplot(
            sc.pp.scale(self.adata, max_value=6, copy=True, layer="raw_value"),
            list(self.adata.var_names), feature,
            dendrogram=True, vmin=-2, vmax=2, cmap="RdBu_r", layer="raw_value",
            show=False, swap_axes=False, use_raw=False, log=False,
            save=f"{file_prefix}.pdf"
        )
        sc.pl.matrixplot(
            sc.pp.scale(self.adata, max_value=6, copy=True, layer="raw_value"),
            list(self.adata.var_names), feature,
            dendrogram=True, vmin=-1, vmax=1, cmap="RdBu_r", layer="raw_value",
            show=False, swap_axes=False, use_raw=False, log=False,
            save=f"{file_prefix}.svg"
        )
        sc.pl.matrixplot(
            self.adata, list(self.adata.var_names), feature,
            dendrogram=True, cmap="Blues", standard_scale="var", layer="raw_value",
            colorbar_title="column scaled\nexpression", swap_axes=False, show=False,
            save=f"{file_prefix}_column_scaled_expression.pdf"
        )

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

        # External plotting libs (as used in your original code)
        # mp: module providing Labels and StackBar
        # ma: module providing ClusterBoard
        # They must already be imported/available in your environment.
        # from your_plot_pkg import mp, ma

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
            raise ValueError(f"`{groupby}` not found in adata.obs.")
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
                out2 = os.path.join(feature_folder, f"{groupby}_by_{feature}_rawcounts.pdf")
                plt.grid(False)
                plt.savefig(out2, bbox_inches="tight", dpi=dpi)
                plt.close()
            except Exception:
                plt.close('all')