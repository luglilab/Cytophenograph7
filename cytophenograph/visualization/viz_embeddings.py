import os, math, re
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib as mpl
from ..utility.PaletteClass import *   # needs sc_color, cet_g_bw, etc.

class VizEmbeddings:
    # ------- Step 1: generation + save CSV -------
    def generation_concatenate(self):
        if self.runtime == "Full":
            adata_df = self.adata.to_df()
            umap_df = pd.DataFrame(self.adata.obsm["X_umap"],
                                   index=self.adata.obs_names, columns=["UMAP_1", "UMAP_2"])
            self.tmp_df = pd.merge(adata_df, umap_df, left_index=True, right_index=True)
            (pd.merge(
                self.tmp_df,
                self.adata.obs[["cluster", "Sample", "Cell_type", "EXP", "ID", "Time_point", "Condition"]],
                left_index=True, right_index=True
            ).to_csv(os.path.join(self.output_folder, f"{self.analysis_name}.csv"), header=True, index=False))
        elif self.runtime == "UMAP":
            self.tmp_df = pd.merge(
                pd.DataFrame(self.adata.X, columns=self.adata.var_names, index=self.adata.obs.index).astype(int),
                pd.DataFrame(self.adata.obsm["X_umap"], columns=["UMAP_1", "UMAP_2"], index=self.adata.obs.index),
                right_index=True, left_index=True
            )
            (pd.merge(
                self.tmp_df,
                self.adata.obs[["Sample", "Cell_type", "EXP", "ID", "Time_point", "Condition"]],
                left_index=True, right_index=True
            ).to_csv(os.path.join(self.output_folder, f"{self.analysis_name}.csv"), header=True, index=False))
        elif self.runtime == "Clustering":
            self.tmp_df = pd.merge(
                pd.DataFrame(self.adata.X, columns=self.adata.var_names, index=self.adata.obs.index).astype(int),
                self.adata.obs[["cluster", "Sample", "Cell_type", "EXP", "ID", "Time_point", "Condition"]],
                right_index=True, left_index=True
            )
            self.tmp_df.to_csv(os.path.join(self.output_folder, f"{self.analysis_name}.csv"), header=True, index=False)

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
        if n <= 10:
            self.umap_palette = list(mpl.colormaps["tab10"].colors)[:n]
        elif 10 < n <= 28:
            self.umap_palette = sc_color[:n]
        else:
            self.umap_palette = cet_g_bw[:n]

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
        for feature in self.feattoplot:
            if feature not in self.adata.obs.columns or feature in {"cluster", "Sample"}:
                continue
            s = self.adata.obs[feature]
            cats = s.astype("category").cat.categories
            n = len(cats)
            if n <= 1: continue
            if n <= 10:
                palette = list(mpl.colormaps["tab10"].colors)[:n]
            elif 10 < n <= 28:
                palette = sc_color[:n]
            else:
                palette = cet_g_bw[:n]
            sc.pl.umap(self.adata, color=feature, title=f"UMAP • {feature}",
                       legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,
                       na_in_legend=False, palette=palette,
                       save=f"_{self.tool}_{feature}.pdf")

    def plot_feature_groups(self, cols=4, max_panels=12, sort="natural"):
        def _natural_key(s: str):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]

        os.makedirs(self.UMAP_subfolder, exist_ok=True)
        sc.settings.figdir = self.UMAP_subfolder

        for feature in self.feattoplot:
            if feature not in self.adata.obs.columns or feature in {"cluster", "Sample"}:
                continue
            s = self.adata.obs[feature]
            if pd.api.types.is_numeric_dtype(s):  # only categorical
                continue

            cats_all = s.astype("category").cat.categories.tolist()
            if len(cats_all) <= 1: continue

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
        for gene in self.adata.var_names:
            sc.pl.umap(self.adata, color=gene, title=gene, layer=layer, cmap="turbo",
                       legend_fontoutline=1, show=False, frameon=False, s=self.dotsize,
                       na_in_legend=False, save=f"{gene}.pdf")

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
        if n <= 10:
            self.umap_pacmap = list(mpl.colormaps["tab10"].colors)[:n]
        elif 10 < n <= 28:
            self.umap_pacmap = sc_color[:n]
        else:
            self.umap_pacmap = cet_g_bw[:n]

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
        for feature in self.feattoplot:
            if feature not in self.adata.obs.columns or feature in {"cluster", "Sample"}:
                continue
            s = self.adata.obs[feature]
            cats = s.astype("category").cat.categories
            n = len(cats)
            if n <= 1: continue
            if n <= 10:
                palette = list(mpl.colormaps["tab10"].colors)[:n]
            elif 10 < n <= 28:
                palette = sc_color[:n]
            else:
                palette = cet_g_bw[:n]
            sc.pl.umap(self.adata, color=feature, title=f"PACMAP • {feature}",
                       legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,
                       na_in_legend=False, palette=palette,
                       save=f"_{self.tool}_{feature}.pdf")

    def plot_feature_groups_pacmap(self):
        sc.settings.figdir = self.PACMAP_subfolder
        for feature in self.feattoplot:
            if feature not in self.adata.obs.columns or feature in {"cluster", "Sample"}:
                continue
            s = self.adata.obs[feature]
            cats = s.astype("category").cat.categories
            n = len(cats)
            if n <= 1: continue
            if n <= 10:
                palette = list(mpl.colormaps["tab10"].colors)[:n]
            elif 10 < n <= 28:
                palette = sc_color[:n]
            else:
                palette = cet_g_bw[:n]
            sc.pl.umap(self.adata, color=feature, title=f"UMAP • {feature}",
                       legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,
                       na_in_legend=False, palette=palette,
                       save=f"_{self.tool}_{feature}.pdf")

    def plot_expression_layer_pacmap(self, layer):
        sc.settings.figdir = self.PACMAP_subfolder2
        for gene in self.adata.var_names:
            sc.pl.umap(self.adata, color=gene, title=gene, layer=layer, cmap="turbo",
                       na_in_legend=False, legend_fontoutline=1, show=False, frameon=False, s=self.dotsize,
                       save=f"{gene}_pacmap.pdf")
