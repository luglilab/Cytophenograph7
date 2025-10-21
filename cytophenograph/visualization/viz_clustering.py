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
        if self.runtime == "UMAP":
            return

        mpl.rcParams.update({"grid.linestyle": ""})
        dpi = getattr(self, "dpi", 300)
        groupby = "pheno_leiden"

        self.FREQUENCY_folder = os.path.join(self.output_folder, "BARPLOT_FREQUENCY")
        self.createdir(self.FREQUENCY_folder)

        if groupby not in self.adata.obs.columns:
            raise ValueError(f"`{groupby}` not found in adata.obs.")

        if not pd.api.types.is_categorical_dtype(self.adata.obs[groupby]):
            self.adata.obs[groupby] = self.adata.obs[groupby].astype("category")

        all_features = [c for c in self.adata.obs.columns if c != groupby]
        features = [f for f in getattr(self, "feattoplot", []) if f in all_features] or all_features

        for feature in features:
            color_key = f"{feature}_colors"
            if color_key not in self.adata.uns:
                continue

            n_unique = self.adata.obs[feature].nunique(dropna=True)
            if not (1 < n_unique < 25):
                continue

            if not pd.api.types.is_categorical_dtype(self.adata.obs[feature]):
                self.adata.obs[feature] = self.adata.obs[feature].astype("category")

            counts = self.adata.obs.groupby([groupby, feature]).size().unstack(fill_value=0)
            if counts.shape[1] == 0:
                continue

            row_sums = counts.sum(axis=1).replace(0, np.nan)
            proportions = counts.div(row_sums, axis=0).fillna(0)

            feature_cats = list(self.adata.obs[feature].cat.categories.astype(str))
            col_order = list(proportions.columns.astype(str))
            raw_colors = list(self.adata.uns[color_key])

            if len(raw_colors) == len(feature_cats):
                cmap = dict(zip(feature_cats, raw_colors))
                colors_for_plot = [cmap.get(c, "#808080") for c in col_order]
            elif len(raw_colors) == len(col_order):
                colors_for_plot = raw_colors
            else:
                colors_for_plot = ["#808080"] * len(col_order)

            feature_folder = os.path.join(self.FREQUENCY_folder, feature)
            self.createdir(feature_folder)

            # ---- Normalized proportions ----
            try:
                cluster_labels = mp.Labels(list(proportions.index.astype(str)))
                sb_norm = mp.StackBar(
                    proportions.T, color=colors_for_plot, width=0.8,
                    orient="h", label="Cell proportion", linewidth=0,
                    legend_kws=dict(title=feature)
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
                    counts.T, color=colors_for_plot, width=0.8,
                    orient="h", label=f"{feature} count", linewidth=0,
                    legend_kws=dict(title=feature)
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
