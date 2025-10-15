import pandas as pd
import numpy as np
import scanpy as sc
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib as mpl
from .LogClass import LoggerSetup
from .PaletteClass import *
import warnings
import pacmap
from seaborn import color_palette
from matplotlib.backends.backend_pdf import PdfPages
import math
import re
warnings.filterwarnings("ignore")
import marsilea as ma
import marsilea.plotter as mp
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

class Visualization:
    """
    A class responsible for visualizing results from single-cell data clustering analysis.
    """

    def __init__(self, adata, output_folder, tool, runtime,analysis_name,feattoplot,dimensionality_reduction):
        """
        Initialize the Visualization class.
        :param adata: AnnData object containing the data.
        :param output_folder: Output folder for saving plots.
        :param tool: The clustering tool used (e.g., Phenograph, VIA, FlowSOM).
        """
        self.adata = adata
        self.output_folder = output_folder
        self.tool = tool
        self.dpi = 300
        self.runtime = runtime
        self.analysis_name = analysis_name
        self.feattoplot = feattoplot
        # Ensure that the logging handler is set up only once
        self.log = LoggerSetup.setup_logging()
        self.dimensionality_reduction = dimensionality_reduction
        sc.settings.autoshow = False
        sc.settings.set_figure_params(dpi = 300, facecolor = 'white', dpi_save = 330,
                                      figsize = (10, 10))

    def runvisualization(self):
        """
        Run the visualization pipeline based on the runtime and dimensionality reduction options.
        """
        self.log.warning("PART 3")
        # Step 1: Generate and concatenate data for visualization
        self.generation_concatenate()
        # Step 2: Dimensionality reduction visualizations
        if self.runtime in ['Full', 'UMAP']:
            if self.dimensionality_reduction == "UMAP":
                self.plot_umap()
            else:
                self.plot_pacmap()
        # Step 3: Clustering visualizations
        if self.runtime in ['Full', 'Clustering']:
            self.matrixplot()
            self.plot_frequency_combined()
        # Step 4: General visualizations
        self.boxplots_proportions_over_obs()
        # self.plot_cell_clusters()
        # self.plot_cell_obs()
        self.plot_dotplot()
        if self.runtime in ['Full', 'UMAP']:
            if self.dimensionality_reduction == "PACMAP":
                self.remove_string_from_pdf_names()

    def generation_concatenate(self):
        """
        Function to concatenate the results of the clustering and the original adata object.
        Return: adata object with the results of the clustering
        """
        if self.runtime == 'Full':
            adata_df = self.adata.to_df()
            umap_df = pd.DataFrame(self.adata.obsm['X_umap'], index = self.adata.obs_names,
                                   columns = ['UMAP_1', 'UMAP_2'])
            self.tmp_df = pd.merge(adata_df, umap_df, left_index = True, right_index = True)
            pd.merge(self.tmp_df, self.adata.obs[['cluster',
                                                  'Sample', 'Cell_type',
                                                  'EXP',
                                                  'ID', 'Time_point',
                                                  'Condition']], left_index=True,
                     right_index=True).to_csv("/".join([self.output_folder, ".".join([self.analysis_name, "csv"])]),
                                              header=True, index=False)
        elif self.runtime == 'UMAP':
            self.tmp_df = pd.merge(pd.DataFrame(self.adata.X,
                                                columns=self.adata.var_names,
                                                index=self.adata.obs.index).astype(int),
                                   pd.DataFrame(self.adata.obsm['X_umap'], columns=['UMAP_1', 'UMAP_2'],
                                                index=self.adata.obs.index),
                                   right_index=True,
                                   left_index=True)
            pd.merge(self.tmp_df, self.adata.obs[['Sample', 'Cell_type',
                                                  'EXP',
                                                  'ID', 'Time_point',
                                                  'Condition']], left_index=True,
                     right_index=True).to_csv("/".join([self.output_folder, ".".join([self.analysis_name, "csv"])]),
                                              header=True, index=False)
        elif self.runtime == 'Clustering':
            self.tmp_df = pd.merge(pd.DataFrame(self.adata.X,
                                                columns=self.adata.var_names,
                                                index=self.adata.obs.index).astype(int),
                                   self.adata.obs[['cluster', 'Sample', 'Cell_type',
                                                   'EXP',
                                                   'ID', 'Time_point',
                                                   'Condition']],
                                   right_index=True,
                                   left_index=True)
            self.tmp_df.to_csv("/".join([self.output_folder, ".".join([self.analysis_name, "csv"])]), header=True,
                               index=False)

    def plot_umap(self):
        """
        Generates UMAP plots and saves them in PDF and SVG formats in designated folders.
        Depending on the runtime mode, it performs the necessary plotting tasks.
        """
        if self.runtime not in ['Full', 'UMAP']:
            return  # Exit if runtime does not require UMAP generation

        # Common setup for all UMAP modes
        self.setup_umap_directories()
        self.dotsize = 30
        self.plot_features()
        self.plot_feature_groups()
        self.scale_data_and_plot_expression()
        n = int(len(self.adata.obs['pheno_leiden'].unique()))
        if n <= 10:
            import matplotlib as mpl
            self.umap_palette = list(mpl.colormaps['tab10'].colors)[:n]
        elif 10 < n <= 28:
            self.umap_palette = PaletteClass.sc_color[:n]
        else:
            self.umap_palette = PaletteClass.cet_g_bw[:n]

        # Additional plotting for 'Full' runtime
        if self.runtime == 'Full':
            # self.palette = color_palette("husl", len(self.adata.obs["pheno_leiden"].unique()))
            self.plot_umap_cluster()

    def plot_pacmap(self):
        """
        Generates PACMAP plots and saves them as PDFs in organized folders.
        """
        if self.runtime not in ['Full', 'UMAP']:
            return  # Exit if runtime does not require UMAP generation
        self.setup_pacmap_directories()
        self.dotsize = 30
        self.plot_features_pacmap()
        self.plot_feature_groups_pacmap()
        self.scale_data_and_plot_expression_pacmap()
        if len(self.adata.obs['pheno_leiden'].unique()) < 10:
            self.umap_palette = "tab10"
        elif (len(self.adata.obs['pheno_leiden'].unique()) >= 10) | (len(self.adata.obs['pheno_leiden'].unique()) < 28):
            self.umap_pacmap = PaletteClass.sc_color[:len(self.adata.obs['pheno_leiden'].unique())]
        else:
            self.umap_pacmap = PaletteClass.cet_g_bw[:len(self.adata.obs['pheno_leiden'].unique())]
        n = int(len(self.adata.obs['pheno_leiden'].unique()))
        if n <= 10:
            import matplotlib as mpl
            self.umap_palette = list(mpl.colormaps['tab10'].colors)[:n]
        elif 10 < n <= 28:
            self.umap_palette = PaletteClass.sc_color[:n]
        else:
            self.umap_palette = PaletteClass.cet_g_bw[:n]

        if self.runtime == 'Full':
            # self.palette = color_palette("husl", len(self.adata.obs["pheno_leiden"].unique()))
            self.plot_pacmap_cluster()


    def setup_umap_directories(self):
        """Creates necessary directories for UMAP plots."""
        self.UMAP_folder = os.path.join(self.output_folder, "UMAP")
        self.UMAP_subfolder = os.path.join(self.UMAP_folder, "UMAP_cluster_and_features")
        self.UMAP_subfolder2 = os.path.join(self.UMAP_folder, "UMAP_marker_expression")

        for folder in [self.UMAP_folder, self.UMAP_subfolder, self.UMAP_subfolder2]:
            os.makedirs(folder, exist_ok=True)

        sc.settings.figdir = self.UMAP_subfolder

    def plot_umap_cluster(self):
        """Plots and saves UMAPs with clustering information."""
        sc.settings.figdir = self.UMAP_subfolder
        sc.pl.umap(self.adata, color="pheno_leiden", title="UMAP Plot", palette=self.umap_palette,
                   legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,
                   save=f"{self.tool}_cluster_{self.dimensionality_reduction.lower()}.pdf")

        sc.pl.umap(self.adata, color="pheno_leiden", title="UMAP Plot", palette=self.umap_palette,
                   legend_loc='on data', legend_fontoutline=4, show=False, frameon=False,
                   s=self.dotsize, save=f"{self.tool}_cluster_legend_on_data_{self.dimensionality_reduction.lower()}.pdf")
        # Save in SVG format
        sc.pl.umap(self.adata, color="pheno_leiden", legend_fontoutline=4, show=False, add_outline=False,
                   frameon=False, legend_loc='on data', title="UMAP Plot", palette=self.umap_palette,
                   s=50, save=f"{self.tool}_cluster_legend_on_data.svg")

    def plot_features(self):
        """Plots UMAPs for each feature in feattoplot (except 'cluster')."""
        sc.settings.figdir = self.UMAP_subfolder
        for feature in self.feattoplot:
            # guard: feature must be in obs
            if feature not in self.adata.obs.columns:
                continue
            s = self.adata.obs[feature]
            # skip special keys or degenerate columns
            if feature in {"cluster", "Sample"}:
                continue
            # categorical feature → build a palette sized to number of categories
            cats = s.astype("category").cat.categories
            n = len(cats)
            if n <= 1:
                continue
            if n <= 10:
                feature_palette = list(mpl.colormaps["tab10"].colors)[:n]
            elif 10 < n <= 28:
                feature_palette = PaletteClass.sc_color[:n]
            else:
                # long distinct palette
                feature_palette = PaletteClass.cet_g_bw[:n]
            sc.pl.umap(
                self.adata,
                color=feature,
                title=f"UMAP • {feature}",
                legend_fontoutline=2,
                show=False,
                frameon=False,
                s=self.dotsize,
                na_in_legend=False,
                palette=feature_palette,
                save=f"_{self.tool}_{feature}.pdf",
            )

    def plot_feature_groups(self, cols: int = 4, max_panels: int = 12, sort: str = "natural"):
        """
        Plot grouped UMAPs for each (categorical) feature in `self.feattoplot`,
        creating a faceted grid where each panel highlights one category (group).

        Args:
            cols: number of columns in the grid.
            max_panels: max number of groups to plot per feature (for readability).
            sort: 'natural' (e.g., SAMPLE1..SAMPLE10), 'freq' (by frequency desc), or 'lex'.
        """
        # Helper: natural sorting (SAMPLE1, SAMPLE2, ..., SAMPLE10)
        def _natural_key(s: str):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]

        # Ensure output dir exists & scanpy writes here by default (only for sc.pl.* save calls)
        os.makedirs(self.UMAP_subfolder, exist_ok=True)
        sc.settings.figdir = self.UMAP_subfolder

        for feature in self.feattoplot:
            # Must exist in .obs
            if feature not in self.adata.obs.columns:
                continue
            # Skip special keys
            if feature in {"cluster", "Sample"}:
                continue

            s = self.adata.obs[feature]
            # Skip numeric features (only categorical here)
            if pd.api.types.is_numeric_dtype(s):
                continue

            # Determine ordered categories
            cats_all = s.astype("category").cat.categories.tolist()
            if len(cats_all) <= 1:
                continue

            if sort == "freq":
                # by frequency (desc)
                order = self.adata.obs[feature].value_counts().index.tolist()
            elif sort == "lex":
                order = sorted(cats_all)
            else:  # 'natural' (default)
                order = sorted(cats_all, key=_natural_key)

            # Lock category order for consistent legends/colors elsewhere
            self.adata.obs[feature] = pd.Categorical(self.adata.obs[feature], categories=order, ordered=True)

            # Limit number of panels
            groups_to_plot = order[:max_panels]
            n = len(groups_to_plot)
            rows = math.ceil(n / cols)

            # Make grid
            fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
            if isinstance(axes, (list, tuple)):
                axes = axes
            else:
                axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

            # Draw each group in its own panel
            for x, ax in zip(groups_to_plot, axes):
                sc.pl.umap(
                    self.adata,
                    color=feature,
                    groups=[x],
                    ax=ax,
                    show=False,
                    frameon=False,
                    na_in_legend=False,
                    title=str(x),
                )

            # Hide any empty subplots
            for ax in axes[n:]:
                ax.axis("off")

            plt.tight_layout()

            # Save ONE PDF per feature
            out_path = os.path.join(self.UMAP_subfolder, f"{self.tool}_{feature}_groups.pdf")
            plt.savefig(out_path, bbox_inches="tight", dpi=getattr(self, "dpi", 300))
            plt.close(fig)

    def scale_data_and_plot_expression(self):
        """Scales adata.X, stores it in a new layer, and plots UMAPs for expression levels."""
        self.scale_data()
        self.plot_expression_layer("scaled01")

    def scale_data(self):
        """Scales adata.X to the range [0,1] and stores in a new layer."""
        scaler = MinMaxScaler(feature_range=(0, 1))
        self.adata.layers['scaled01'] = scaler.fit_transform(self.adata.X)

    def plot_expression_layer(self, layer):
        """Plots UMAPs for each gene in adata.var_names, colored by expression in the given layer."""
        sc.settings.figdir = self.UMAP_subfolder2
        self.subsample_adata_plotting()
        # sc.pl.umap(self.adata_downsampled, color=self.adata.var_names, layer=layer,
        #            ncols=5, cmap="turbo",show=False,
        #            save=f"MarkerExpression.pdf")
        for gene in self.adata.var_names:
            sc.pl.umap(self.adata, color=gene, title=gene, layer=layer, cmap='turbo',
                       legend_fontoutline=1, show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                       save=f"{gene}.pdf")

    def plot_frequency_combined(self):
        """
        Create ClusterBoard stacked barplots (normalized + raw) per obs feature.
        Conditions to plot a feature:
          - adata.uns has "<feature>_colors"
          - 1 < n_unique(feature) < 25
        Saves into:
          <output_folder>/BARPLOT_FREQUENCY/ClusterBoard/<feature>/
        """
        if self.runtime == 'UMAP':
            return
        mpl.rcParams.update({
            "grid.linestyle": ""
        })
        groupby = "pheno_leiden"

        # Base folders
        self.FREQUENCY_folder = os.path.join(self.output_folder, "BARPLOT_FREQUENCY")
        self.createdir(self.FREQUENCY_folder)

        # Sanity checks
        if groupby not in self.adata.obs.columns:
            raise ValueError(f"`{groupby}` not found in adata.obs.")

        # Ensure categorical for stable order
        if not pd.api.types.is_categorical_dtype(self.adata.obs[groupby]):
            self.adata.obs[groupby] = self.adata.obs[groupby].astype("category")

        # Decide which features to iterate
        all_features = [c for c in self.adata.obs.columns if c != groupby]
        if getattr(self, "feattoplot", None):
            # keep only requested features if provided
            features = [f for f in self.feattoplot if f in all_features]
        else:
            features = all_features

        for feature in features:
            # Condition 1: colors exist
            color_key = f"{feature}_colors"
            if color_key not in self.adata.uns:
                continue

            # Condition 2: category count limits
            n_unique = self.adata.obs[feature].nunique(dropna=True)
            if not (1 < n_unique < 25):
                continue

            # Ensure categorical for consistent category order
            if not pd.api.types.is_categorical_dtype(self.adata.obs[feature]):
                self.adata.obs[feature] = self.adata.obs[feature].astype("category")

            # Compute counts table: rows = groupby, cols = feature categories
            counts = (
                self.adata.obs.groupby([groupby, feature])
                .size()
                .unstack(fill_value=0)
            )
            if counts.shape[1] == 0:
                continue

            # Normalized proportions (row-wise)
            row_sums = counts.sum(axis=1).replace(0, np.nan)
            proportions = counts.div(row_sums, axis=0).fillna(0)

            # Align colors to column order
            feature_cats = list(self.adata.obs[feature].cat.categories.astype(str))
            col_order = list(proportions.columns.astype(str))
            raw_colors = list(self.adata.uns[color_key])

            if len(raw_colors) == len(feature_cats):
                color_map = dict(zip(feature_cats, raw_colors))
                colors_for_plot = [color_map.get(c, "#808080") for c in col_order]
            elif len(raw_colors) == len(col_order):
                colors_for_plot = raw_colors
            else:
                colors_for_plot = ["#808080"] * len(col_order)

            # Output folder per feature
            feature_folder = os.path.join(self.FREQUENCY_folder, feature)
            self.createdir(feature_folder)

            # --------- PLOT 1: Normalized (proportions) ---------
            try:
                cluster_labels = mp.Labels(list(proportions.index.astype(str)))
                sb_norm = mp.StackBar(
                    proportions.T,  # segments x bars
                    color=colors_for_plot,
                    width=0.8,
                    orient="h",
                    label=f"Cell proportion",
                    linewidth=0,
                    legend_kws=dict(title=feature)
                )
                cb_norm = ma.ClusterBoard(proportions.to_numpy(), width=3, height=3, margin=0.2)
                cb_norm.add_layer(sb_norm)
                cb_norm.add_left(cluster_labels, size=0.5, pad=0.2)
                cb_norm.add_dendrogram("left", add_meta=False, linewidth=1, size=0.6)
                cb_norm.add_legends()
                cb_norm.render()

                fname_norm = os.path.join(feature_folder, f"{groupby}_by_{feature}_normalized.pdf")
                plt.grid(False)
                plt.savefig(fname_norm, bbox_inches="tight", dpi=self.dpi)
                plt.close()
                # print(f"Saved: {fname_norm}")
            except Exception as e:
                plt.close()
                # print(f"[WARN] Skipped normalized plot for {feature}: {e}")

            # --------- PLOT 2: Raw counts (unnormalized) ---------
            try:
                cluster_labels = mp.Labels(list(counts.index.astype(str)))
                sb_raw = mp.StackBar(
                    counts.T,
                    color=colors_for_plot,
                    width=0.8,
                    orient="h",
                    label=f"{feature} count",
                    linewidth=0,
                    legend_kws=dict(title=feature)
                )
                cb_raw = ma.ClusterBoard(counts.to_numpy(), width=3, height=3, margin=0.2)
                cb_raw.add_layer(sb_raw)
                cb_raw.add_left(cluster_labels, size=0.5, pad=0.2)
                # cb_raw.add_dendrogram("left", add_meta=False, linewidth=1, size=0.6)
                cb_raw.add_legends()
                cb_raw.render()

                fname_raw = os.path.join(feature_folder, f"{groupby}_by_{feature}_rawcounts.pdf")
                plt.grid(False)
                plt.savefig(fname_raw, bbox_inches="tight", dpi=self.dpi)
                plt.close()
                #print(f"Saved: {fname_raw}")
            except Exception as e:
                plt.close()
                #print(f"[WARN] Skipped raw plot for {feature}: {e}")

    def matrixplot(self):
        """
        Generates matrix plots for `pheno_leiden` and each feature in `feattoplot`.
        Saves each plot as PDF and SVG.
        """
        self.setup_matrixplot_directory()

        # Plot matrixplot for pheno_leiden and additional features
        self.plot_matrixplot_feature("pheno_leiden", "matrixplot_mean_z_score")

    def setup_matrixplot_directory(self):
        """Sets up directory for saving matrixplot files."""
        self.matrixplot_folder = os.path.join(self.output_folder, "HEATMAP")
        os.makedirs(self.matrixplot_folder, exist_ok=True)
        sc.settings.figdir = self.matrixplot_folder

    def plot_matrixplot_feature(self, feature, file_prefix):
        """Plots and saves matrixplot for a specific feature."""
        # Z-score scaled matrixplot
        sc.pl.matrixplot(
            sc.pp.scale(self.adata, max_value=6, copy=True, layer="raw_value"),
            list(self.adata.var_names), feature,
            dendrogram=True, vmin=-2, vmax=2, cmap='RdBu_r', layer="raw_value",
            show=False, swap_axes=False, use_raw=False, log=False,
            save=f"{file_prefix}.pdf"
        )
        sc.pl.matrixplot(
            sc.pp.scale(self.adata, max_value=6, copy=True, layer="raw_value"),
            list(self.adata.var_names), feature,
            dendrogram=True, vmin=-1, vmax=1, cmap='RdBu_r', layer="raw_value",
            show=False, swap_axes=False, use_raw=False, log=False,
            save=f"{file_prefix}.svg"
        )

        # Column scaled expression matrixplot
        sc.pl.matrixplot(
            self.adata, list(self.adata.var_names), feature,
            dendrogram=True, cmap='Blues', standard_scale='var', layer="raw_value",
            colorbar_title='column scaled\nexpression',
            swap_axes=False, show=False,
            save=f"{file_prefix}_column_scaled_expression.pdf"
        )

    def subsample_adata_plotting(self):
        """
        Subsample the AnnData object for plotting.
        Returns: Subsampled AnnData object.
        """
        np.random.seed(42)
        indices = np.random.choice(self.adata.obs.index, size=min(5000, len(self.adata.obs.index)), replace=False)
        self.adata_downsampled = self.adata[indices].copy()

    def createdir(self, directory):
        """
        Helper function to create a directory if it doesn't exist.
        :param directory: The path of the directory to create.
        """
        if not os.path.exists(directory):
            os.makedirs(directory)

    def setup_pacmap_directories(self):
        """Sets up directories for PACMAP plots."""
        self.PACMAP_folder = os.path.join(self.output_folder, "PACMAP")
        self.PACMAP_subfolder = os.path.join(self.PACMAP_folder, "PACMAP_cluster_and_features")
        self.PACMAP_subfolder2 = os.path.join(self.PACMAP_folder, "PACMAP_marker_expression")

        for folder in [self.PACMAP_folder, self.PACMAP_subfolder, self.PACMAP_subfolder2]:
            os.makedirs(folder, exist_ok=True)

        sc.settings.figdir = self.PACMAP_subfolder

    def plot_pacmap_cluster(self):
        """Plots and saves PACMAP embeddings with clustering information."""
        sc.settings.figdir = self.PACMAP_subfolder
        sc.pl.umap(self.adata, color="pheno_leiden", title="PACMAP Plot", palette=self.umap_pacmap,
                   legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                   save=f"{self.dimensionality_reduction.lower()}_cluster_{self.tool}.pdf")

        sc.pl.umap(self.adata, color="pheno_leiden", title="PACMAP Plot", palette=self.umap_pacmap,
                   legend_loc='on data', legend_fontoutline=4, show=False, frameon=False,na_in_legend=False,
                   s=self.dotsize, save=f"{self.dimensionality_reduction.lower()}_cluster_legend_on_data_{self.tool}.pdf")

        sc.pl.umap(self.adata, color="pheno_leiden", legend_fontoutline=4, show=False, add_outline=False,
                   frameon=False, legend_loc='on data', title="PACMAP Plot", palette=self.umap_pacmap,
                   s=50, save=f"{self.tool}_cluster_legend_on_data.svg")

    def plot_features_pacmap(self):
        """Plots PACMAPs for each feature in feattoplot (except 'cluster')."""
        sc.settings.figdir = self.PACMAP_folder
        for feature in self.feattoplot:
            # guard: feature must be in obs
            if feature not in self.adata.obs.columns:
                continue
            s = self.adata.obs[feature]
            # skip special keys or degenerate columns
            if feature in {"cluster", "Sample"}:
                continue
            # categorical feature → build a palette sized to number of categories
            cats = s.astype("category").cat.categories
            n = len(cats)
            if n <= 1:
                continue
            if n <= 10:
                feature_palette = list(mpl.colormaps["tab10"].colors)[:n]
            elif 10 < n <= 28:
                feature_palette = PaletteClass.sc_color[:n]
            else:
                # long distinct palette
                feature_palette = PaletteClass.cet_g_bw[:n]
            sc.pl.umap(
                self.adata,
                color=feature,
                title=f"PACMAP • {feature}",
                legend_fontoutline=2,
                show=False,
                frameon=False,
                s=self.dotsize,
                na_in_legend=False,
                palette=feature_palette,
                save=f"_{self.tool}_{feature}.pdf",
            )

    def plot_feature_groups_pacmap(self):
        """Plots UMAPs for each feature in feattoplot (except 'cluster')."""
        sc.settings.figdir = self.PACMAP_subfolder
        for feature in self.feattoplot:
            # guard: feature must be in obs
            if feature not in self.adata.obs.columns:
                continue
            s = self.adata.obs[feature]
            # skip special keys or degenerate columns
            if feature in {"cluster", "Sample"}:
                continue
            # categorical feature → build a palette sized to number of categories
            cats = s.astype("category").cat.categories
            n = len(cats)
            if n <= 1:
                continue
            if n <= 10:
                feature_palette = list(mpl.colormaps["tab10"].colors)[:n]
            elif 10 < n <= 28:
                feature_palette = PaletteClass.sc_color[:n]
            else:
                # long distinct palette
                feature_palette = PaletteClass.cet_g_bw[:n]
            sc.pl.umap(
                self.adata,
                color=feature,
                title=f"UMAP • {feature}",
                legend_fontoutline=2,
                show=False,
                frameon=False,
                s=self.dotsize,
                na_in_legend=False,
                palette=feature_palette,
                save=f"_{self.tool}_{feature}.pdf",
            )
    # def plot_feature_groups_pacmap(self):
    #     """Plots grouped PACMAPs for each feature in feattoplot, highlighting unique categories."""
    #     for feature in self.feattoplot:
    #         if feature == "cluster" or len(self.adata.obs[feature].unique()) <= 1:
    #             continue
    #         for group in self.adata.obs[feature].unique():
    #             sc.pl.umap(self.adata, color=feature, groups=[group], title="PACMAP Plot",
    #                        legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,na_in_legend=False,
    #                        save=f"{feature}_{group}_{self.dimensionality_reduction.lower()}.pdf")

    def scale_data_and_plot_expression_pacmap(self):
        """Scales adata.X, stores it in a new layer, and plots PACMAPs for expression levels."""
        self.scale_data()
        self.plot_expression_layer_pacmap("scaled01")

    def scale_data(self):
        """Scales adata.X to the range [0,1] and stores in a new layer."""
        scaler = MinMaxScaler(feature_range=(0, 1))
        self.adata.layers['scaled01'] = scaler.fit_transform(self.adata.X)

    def plot_expression_layer_pacmap(self, layer):
        """Plots PACMAPs for each gene in adata.var_names, colored by expression in the given layer."""
        sc.settings.figdir = self.PACMAP_subfolder2
        for gene in self.adata.var_names:
            sc.pl.umap(self.adata, color=gene, title=gene, layer=layer, cmap='turbo',na_in_legend=False,
                       legend_fontoutline=1, show=False, frameon=False, s=self.dotsize,
                       save=f"{gene}_{self.dimensionality_reduction.lower()}.pdf")

    def plot_dotplot(self):
        """
        """
        mpl.rcParams.update({
            "grid.linestyle": ""
        })
        dot_folder = os.path.join(self.output_folder, "Dotplot")
        self.createdir(dot_folder)
        for feature in ['Condition','EXP',"pheno_leiden"]:
                # Ensure the feature is present in obs
            if feature not in self.adata.obs.columns:
                continue
            if feature=="cluster":
                 continue
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            sc.pl.dotplot(self.adata, self.adata.var_names, groupby=feature, expression_cutoff=0.5, standard_scale='var',
                      layer="scaled01", colorbar_title="MFI",
                      dendrogram=True, ax=ax)
            plt.tight_layout()
            plt.savefig(os.path.join(dot_folder, f"Dotplot_{feature}.pdf"), dpi=self.dpi, bbox_inches='tight', format="pdf")
            plt.close()

    def remove_string_from_pdf_names(self):
        """
        Removes a specified string from the filenames of all PDF files in the given folders.
        """
        if self.runtime == "UMAP":
            for folder_path in [self.PACMAP_subfolder, self.PACMAP_subfolder2]:
                # Check if the folder exists
                if not os.path.isdir(folder_path):
                    print(f"The folder '{folder_path}' does not exist. Skipping.")
                    continue
                # Iterate through all files in the folder
                for filename in os.listdir(folder_path):
                    # Check if the file is a PDF and contains the string to remove
                    if filename.endswith(".pdf") and "umap" in filename:
                        # Define the old and new file paths
                        old_file_path = os.path.join(folder_path, filename)
                        new_filename = filename.replace("umap", "")
                        new_file_path = os.path.join(folder_path, new_filename)

                        # Rename the file
                        os.rename(old_file_path, new_file_path)
        else:
            for folder_path in [self.subfolder3, self.PACMAP_subfolder, self.PACMAP_subfolder2]:
                # Check if the folder exists
                if not os.path.isdir(folder_path):
                    print(f"The folder '{folder_path}' does not exist. Skipping.")
                    continue
                # Iterate through all files in the folder
                for filename in os.listdir(folder_path):
                    # Check if the file is a PDF and contains the string to remove
                    if filename.endswith(".pdf") and "umap" in filename:
                        # Define the old and new file paths
                        old_file_path = os.path.join(folder_path, filename)
                        new_filename = filename.replace("umap", "")
                        new_file_path = os.path.join(folder_path, new_filename)

                        # Rename the file
                        os.rename(old_file_path, new_file_path)

    def save_all_density_plot(self):
        density_plot_folder = os.path.join(self.output_folder, "Density_plot")
        self.createdir(density_plot_folder)
        sc.settings.figdir = density_plot_folder
        for feature in self.feattoplot:
            if feature == "cluster" or len(self.adata.obs[feature].unique()) <= 1 or feature == "Sample":
                continue
            df = pd.DataFrame(self.adata.X, columns=self.adata.var_names)
            # Ensure obs_col exists in adata.obs
            df[feature] = self.adata.obs[feature].astype(str).values
            num_vars = len(self.adata.var_names)
            cols = 5  # Number of columns in the grid
            rows = math.ceil((num_vars + 1) / cols)  # +1 for the legend subplot
            # Create a figure with subplots
            fig, axes = plt.subplots(nrows=rows, ncols=cols, figsize=(cols * 3, rows * 3),
                                     constrained_layout=True)
            axes = axes.flatten()
            # Get unique colors for consistent hue assignment
            color_palette = sns.color_palette(n_colors=len(df[feature].unique()))

            # Store all density plots
            for i, var in enumerate(self.adata.var_names):
                sns.kdeplot(data=df, x=var, hue=feature,
                            palette=color_palette, common_norm=False,
                            fill=True,
                            alpha=0.3,
                            ax=axes[i])
                axes[i].set_title(var, fontsize=10)
                axes[i].set_xlabel("")
                axes[i].set_ylabel("")
                axes[i].legend_.remove()
                axes[i].grid(False)
                axes[i].tick_params(axis='both', which='major', labelsize=7)
                axes[i].tick_params(axis='both', which='minor', labelsize=5)

            # Create the last subplot for the legend only
            legend_ax = axes[num_vars]  # Next available subplot
            legend_ax.axis("off")  # Hide axes
            # Hide any remaining empty subplots
            for i in range(len(axes)):
                if i > num_vars:
                    axes[i].axis("off")

            fig.legend(list(self.adata.obs[feature].astype(str).unique()),
                       loc="upper center", bbox_to_anchor=(0.5, -0.02),
                       ncols=5)
            # Save to a single-page PDF
            with PdfPages(os.path.join(density_plot_folder,
                                       f"DensityPlot_{feature}.pdf")) as pdf:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close()

    def _natural_sort_labels(self,labels):
        """Return labels sorted numerically when possible, else natural (1,2,10)."""
        labels = [str(x) for x in labels]
        nums = pd.to_numeric(labels, errors="coerce")
        if np.isfinite(nums).all():
            # all numeric → sort by integer value
            return [x for _, x in sorted(zip(nums, labels), key=lambda t: t[0])]

        # mixed/non-numeric → natural sort chunks
        def keyfunc(s):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

        return sorted(labels, key=keyfunc)

    def boxplots_proportions_over_obs(
            self,
            cell_type_col: str = "pheno_leiden",
            sample_col: str = "Sample",
            outdir_name: str = "BOXPLOT_PROPORTIONS",
            min_levels: int = 2,
            max_levels: int = 6,  # strictly < 6 as requested
            dpi: int = 300):
        """
        For each categorical column in adata.obs, generate a PDF boxplot of
        per-sample cell-type proportions versus that column (used as 'Condition'),
        IF:
          1) adata.uns has '<column>_colors'
          2) 1 < n_unique(column) < 6

        Saves PDFs to: <output_folder>/<outdir_name>/<column>.pdf
        """
        mpl.rcParams.update({
            "grid.linestyle": ""
        })

        # guards
        for needed in (cell_type_col, sample_col):
            if needed not in self.adata.obs.columns:
                raise KeyError(f"`{needed}` not found in adata.obs")

        self.BOXPLOT_folder = os.path.join(self.output_folder, "BOXPLOT_FREQUENCY")
        self.createdir(self.BOXPLOT_folder)
        out_dir = self.BOXPLOT_folder

        ct = self.adata.obs[cell_type_col].astype(str)
        sm = self.adata.obs[sample_col].astype(str)

        counts = (
            self.adata.obs
            .assign(__ct=ct, __sm=sm)
            .groupby(["__sm", "__ct"])
            .size()
            .unstack(fill_value=0)
        )
        if counts.shape[0] == 0 or counts.shape[1] == 0:
            raise ValueError("Empty counts table—check your 'cell_type_col' and 'sample_col'.")

        props = counts.div(counts.sum(axis=1), axis=0)

        # iterate over obs features
        for feature in self.adata.obs.columns:
            # skip keys that are not conditions or would be nonsense to plot
            if feature in {cell_type_col, sample_col, "cluster"}:
                continue
            s = self.adata.obs[feature]
            # must be categorical-like (skip pure numeric)
            if pd.api.types.is_numeric_dtype(s):
                continue
            # unique levels
            levels = s.astype(str).unique().tolist()
            n_levels = len(levels)

            # criterion (2): 1 < n_unique < 6
            if not (min_levels <= n_levels <= max_levels):
                continue
            # criterion (1): colors available in adata.uns
            color_key = f"{feature}_colors"
            if color_key not in self.adata.uns:
                continue
            # palette from uns, aligned to ordered hue levels
            raw_colors = list(self.adata.uns[color_key])
            # use first-appearance order of levels
            hue_order = levels
            palette = {lvl: raw_colors[i % len(raw_colors)] for i, lvl in enumerate(hue_order)}

            # map sample -> feature (Condition)
            sample_to_feat = (
                pd.DataFrame({sample_col: sm, feature: s.astype(str)})
                .drop_duplicates(subset=[sample_col], keep="first")
                .set_index(sample_col)[feature])

            feat_series = sample_to_feat.reindex(props.index)
            # if some samples miss a value, drop those rows for plotting
            mask = feat_series.notna()
            if mask.sum() == 0:
                continue
            props_use = props.loc[mask]
            feat_use = feat_series.loc[mask]

            # long format for seaborn
            long = (
                props_use
                .assign(**{feature: feat_use.values})
                .reset_index(names=sample_col)
                .melt(id_vars=[sample_col, feature],
                      var_name="Cell type", value_name="Proportion")
                .dropna(subset=["Proportion"])
            )
            if long.empty:
                continue
            # autosize: width scales with #cell types, height fixed
            n_ct = props_use.shape[1]
            fig_w = min(max(8, 0.6 * n_ct), 24)
            fig_h = 5

            plt.figure(figsize=(fig_w, fig_h))
            celltype_order = self._natural_sort_labels(props_use.columns.astype(str))
            ax = sns.boxplot(
                data=long,
                x="Cell type",
                y="Proportion",
                hue=feature,
                order=celltype_order,
                hue_order=hue_order,
                palette=palette,
                fliersize=2,
                linewidth=1)
            ax.set_xlabel("Cell type")
            ax.set_ylabel("Proportion")
            ax.set_ylim(0, min(1.0, long["Proportion"].max() * 1.1))
            ax.set_title(f"Proportions by {feature}")
            # readability for many cell types
            if n_ct > 12:
                ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="right")
            sns.despine()
            plt.tight_layout()
            # save
            safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in feature)
            out_pdf = os.path.join(out_dir, f"{safe_name}.pdf")
            plt.grid(False)
            plt.savefig(out_pdf, dpi=dpi, bbox_inches="tight")
            plt.close()

