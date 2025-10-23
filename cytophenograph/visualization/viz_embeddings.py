import math
import os
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
from ..utility.PaletteClass import *   # needs sc_color, cet_g_bw, etc.

class VizEmbeddings:
    # ------- Step 1: generation + save CSV -------
    def generation_concatenate(self):
        obs_cols = ["Sample", "Cell_type", "EXP", "ID", "Time_point", "Condition"]
        runtime_obs = {
            "Full": ["cluster", *obs_cols],
            "UMAP": obs_cols,
            "Clustering": ["cluster", *obs_cols],
        }

        if self.runtime not in runtime_obs:
            return

        base_df = (
            self.adata.to_df()
            if self.runtime == "Full"
            else pd.DataFrame(
                self.adata.X, columns=self.adata.var_names, index=self.adata.obs.index
            ).astype(int)
        )

        if self.runtime in {"Full", "UMAP"}:
            umap_df = pd.DataFrame(
                self.adata.obsm["X_umap"], index=self.adata.obs_names, columns=["UMAP_1", "UMAP_2"]
            )
            base_df = base_df.merge(umap_df, left_index=True, right_index=True)

        self.tmp_df = base_df
        (self.tmp_df
         .merge(self.adata.obs[runtime_obs[self.runtime]], left_index=True, right_index=True)
         .to_csv(os.path.join(self.output_folder, f"{self.analysis_name}.csv"), header=True, index=False))

    # ------- UMAP -------
    def setup_umap_directories(self):
        self.UMAP_folder    = os.path.join(self.output_folder, "UMAP")
        self.UMAP_subfolder = os.path.join(self.UMAP_folder, "UMAP_cluster_and_features")
        self.UMAP_subfolder2= os.path.join(self.UMAP_folder, "UMAP_marker_expression")
        for f in (self.UMAP_folder, self.UMAP_subfolder, self.UMAP_subfolder2):
            os.makedirs(f, exist_ok=True)
        sc.settings.figdir = self.UMAP_subfolder

    def plot_umap(self):
        if self.runtime not in ["Full", "UMAP"]:
            return
        self.setup_umap_directories()
        self.dotsize = 30
        self.plot_features()
        self.plot_feature_groups()

        self.scale_data()
        self.plot_expression_layer("scaled01")

        n = int(self.adata.obs["pheno_leiden"].nunique())
        self.umap_palette = self._categorical_palette(n)

        if self.runtime == "Full":
            self.plot_umap_cluster()

    def plot_umap_cluster(self):
        sc.settings.figdir = self.UMAP_subfolder
        sc.pl.umap(self.adata, color="pheno_leiden", title="UMAP Plot", palette=self.umap_palette,
                   legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,
                   save=f"{self.tool}_cluster_umap.pdf")
        sc.pl.umap(self.adata, color="pheno_leiden", title="UMAP Plot", palette=self.umap_palette,
                   legend_loc="on data", legend_fontoutline=4, show=False, frameon=False, s=self.dotsize,
                   save=f"{self.tool}_cluster_legend_on_data_umap.pdf")
        sc.pl.umap(self.adata, color="pheno_leiden", legend_fontoutline=4, show=False, add_outline=False,
                   frameon=False, legend_loc="on data", title="UMAP Plot", palette=self.umap_palette,
                   s=50, save=f"{self.tool}_cluster_legend_on_data.svg")

    def plot_features(self):
        sc.settings.figdir = self.UMAP_subfolder
        for feature, cats in self._iter_categorical_features():
            n = len(cats)
            if n <= 1:
                continue
            palette = self._categorical_palette(n)
            sc.pl.umap(
                self.adata,
                color=feature,
                title=f"UMAP • {feature}",
                legend_fontoutline=2,
                show=False,
                frameon=False,
                s=self.dotsize,
                na_in_legend=False,
                palette=palette,
                save=f"_{self.tool}_{feature}.pdf",
            )

    def plot_feature_groups(self, cols=4, max_panels=12, sort="natural"):
        def _natural_key(s: str):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]

        os.makedirs(self.UMAP_subfolder, exist_ok=True)
        sc.settings.figdir = self.UMAP_subfolder

        for feature, cats_all in self._iter_categorical_features(skip_numeric=True):
            cats_all = list(cats_all)
            if len(cats_all) <= 1:
                continue

            if sort == "freq":
                order = self.adata.obs[feature].value_counts().index.tolist()
            elif sort == "lex":
                order = sorted(cats_all)
            else:
                order = sorted(cats_all, key=_natural_key)

            self.adata.obs[feature] = pd.Categorical(self.adata.obs[feature], categories=order, ordered=True)
            groups_to_plot = order[:max_panels]
            n = len(groups_to_plot)
            rows = math.ceil(n / cols)

            fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
            axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

            for x, ax in zip(groups_to_plot, axes):
                sc.pl.umap(self.adata, color=feature, groups=[x], ax=ax, show=False,
                           frameon=False, na_in_legend=False, title=str(x))
            for ax in axes[n:]: ax.axis("off")

            plt.tight_layout()
            out_path = os.path.join(self.UMAP_subfolder, f"{self.tool}_{feature}_groups.pdf")
            plt.savefig(out_path, bbox_inches="tight", dpi=getattr(self, "dpi", 300))
            plt.close(fig)

    def plot_expression_layer(self, layer):
        sc.settings.figdir = self.UMAP_subfolder2
        self.subsample_adata_plotting()
        self._plot_expression(layer, suffix="")

    # ------- PACMAP -------
    def setup_pacmap_directories(self):
        self.PACMAP_folder     = os.path.join(self.output_folder, "PACMAP")
        self.PACMAP_subfolder  = os.path.join(self.PACMAP_folder, "PACMAP_cluster_and_features")
        self.PACMAP_subfolder2 = os.path.join(self.PACMAP_folder, "PACMAP_marker_expression")
        for f in (self.PACMAP_folder, self.PACMAP_subfolder, self.PACMAP_subfolder2):
            os.makedirs(f, exist_ok=True)
        sc.settings.figdir = self.PACMAP_subfolder

    def plot_pacmap(self):
        if self.runtime not in ["Full", "UMAP"]:
            return
        self.setup_pacmap_directories()
        self.dotsize = 30
        self.plot_features_pacmap()
        self.plot_feature_groups_pacmap()

        self.scale_data()
        self.plot_expression_layer_pacmap("scaled01")

        n = int(self.adata.obs["pheno_leiden"].nunique())
        self.umap_pacmap = self._categorical_palette(n)

        if self.runtime == "Full":
            self.plot_pacmap_cluster()

    def plot_pacmap_cluster(self):
        sc.settings.figdir = self.PACMAP_subfolder
        sc.pl.umap(self.adata, color="pheno_leiden", title="PACMAP Plot", palette=self.umap_pacmap,
                   legend_fontoutline=2, show=False, frameon=False, s=self.dotsize, na_in_legend=False,
                   save=f"pacmap_cluster_{self.tool}.pdf")
        sc.pl.umap(self.adata, color="pheno_leiden", title="PACMAP Plot", palette=self.umap_pacmap,
                   legend_loc="on data", legend_fontoutline=4, show=False, frameon=False, na_in_legend=False,
                   s=self.dotsize, save=f"pacmap_cluster_legend_on_data_{self.tool}.pdf")
        sc.pl.umap(self.adata, color="pheno_leiden", legend_fontoutline=4, show=False, add_outline=False,
                   frameon=False, legend_loc="on data", title="PACMAP Plot", palette=self.umap_pacmap,
                   s=50, save=f"{self.tool}_cluster_legend_on_data.svg")

    def plot_features_pacmap(self):
        sc.settings.figdir = self.PACMAP_folder
        for feature, cats in self._iter_categorical_features():
            n = len(cats)
            if n <= 1:
                continue
            palette = self._categorical_palette(n)
            sc.pl.umap(
                self.adata,
                color=feature,
                title=f"PACMAP • {feature}",
                legend_fontoutline=2,
                show=False,
                frameon=False,
                s=self.dotsize,
                na_in_legend=False,
                palette=palette,
                save=f"_{self.tool}_{feature}.pdf",
            )

    def plot_feature_groups_pacmap(self):
        sc.settings.figdir = self.PACMAP_subfolder
        for feature, cats in self._iter_categorical_features():
            n = len(cats)
            if n <= 1:
                continue
            palette = self._categorical_palette(n)
            sc.pl.umap(
                self.adata,
                color=feature,
                title=f"UMAP • {feature}",
                legend_fontoutline=2,
                show=False,
                frameon=False,
                s=self.dotsize,
                na_in_legend=False,
                palette=palette,
                save=f"_{self.tool}_{feature}.pdf",
            )

    def plot_expression_layer_pacmap(self, layer):
        sc.settings.figdir = self.PACMAP_subfolder2
        self._plot_expression(layer, suffix="_pacmap")

    # ------- Helpers -------
    def _iter_categorical_features(self, *, skip_numeric=False):
        for feature in self.feattoplot:
            if feature not in self.adata.obs.columns or feature in {"cluster", "Sample"}:
                continue
            series = self.adata.obs[feature]
            if skip_numeric and pd.api.types.is_numeric_dtype(series):
                continue
            yield feature, series.astype("category").cat.categories

    @staticmethod
    def _categorical_palette(n):
        if n <= 10:
            return list(mpl.colormaps["tab10"].colors)[:n]
        if n <= 28:
            return sc_color[:n]
        return cet_g_bw[:n]

    def _plot_expression(self, layer, suffix):
        for gene in self.adata.var_names:
            sc.pl.umap(
                self.adata,
                color=gene,
                title=gene,
                layer=layer,
                cmap="turbo",
                legend_fontoutline=1,
                show=False,
                frameon=False,
                s=self.dotsize,
                na_in_legend=False,
                save=f"{gene}{suffix}.pdf",
            )
