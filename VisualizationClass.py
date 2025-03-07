import pandas as pd
import numpy as np
import scanpy as sc
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from LogClass import LoggerSetup
import warnings
import pacmap
from seaborn import color_palette
from matplotlib.backends.backend_pdf import PdfPages
import math
warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA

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
        self.log.info("PART 3: Visual-output geneation")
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
            self.plot_frequency_combined()
            self.matrixplot()
        # Step 4: General visualizations
        self.plot_cell_clusters()
        self.plot_cell_obs()
        self.plot_pca()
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

        # Plot features and feature groups for both 'Full' and 'UMAP' runtimes
        self.plot_features()
        self.plot_feature_groups()
        self.scale_data_and_plot_expression()

        # Additional plotting for 'Full' runtime
        if self.runtime == 'Full':
            self.palette = color_palette("husl", len(self.adata.obs["pheno_leiden"].unique()))
            self.plot_umap_cluster()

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
        sc.pl.umap(self.adata, color="pheno_leiden", title="UMAP Plot", palette=self.palette,
                   legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,
                   save=f"{self.tool}_cluster_{self.dimensionality_reduction.lower()}.pdf")

        sc.pl.umap(self.adata, color="pheno_leiden", title="UMAP Plot", palette=self.palette,
                   legend_loc='on data', legend_fontoutline=4, show=False, frameon=False,
                   s=self.dotsize, save=f"{self.tool}_cluster_legend_on_data_{self.dimensionality_reduction.lower()}.pdf")
        # Save in SVG format
        sc.pl.umap(self.adata, color="pheno_leiden", legend_fontoutline=4, show=False, add_outline=False,
                   frameon=False, legend_loc='on data', title="UMAP Plot", palette=self.palette,
                   s=50, save=f"{self.tool}_cluster_legend_on_data.svg")

    def plot_features(self):
        """Plots UMAPs for each feature in feattoplot (except 'cluster')."""
        sc.settings.figdir = self.UMAP_subfolder
        for feature in self.feattoplot:
            if (feature == "cluster") or (feature == "Sample") or len(self.adata.obs[feature].unique()) <= 1:
                continue
            sc.pl.umap(self.adata, color=feature, title="UMAP Plot", legend_fontoutline=2,
                       show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                       save=f"{self.tool}_{feature}.pdf")

    def plot_feature_groups(self):
        """Plots grouped UMAPs for each feature in feattoplot, highlighting unique categories."""
        for feature in self.feattoplot:
            if (feature == "cluster") or (feature == "Sample") or len(self.adata.obs[feature].unique()) <= 1:
                continue
            for group in self.adata.obs[feature].unique():
                sc.pl.umap(self.adata, color=feature, groups=[group], title="UMAP Plot",
                           legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                           save=f"{feature}_{group}.pdf")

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
        for gene in self.adata.var_names:
            sc.pl.umap(self.adata, color=gene, title=gene, layer=layer, cmap='turbo',
                       legend_fontoutline=1, show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                       save=f"{gene}.pdf")

    def plot_frequency_combined(self):
        """
        Combined function to plot frequencies with bar plots and dendrograms for clusters per combinations
        of specified variables (e.g., Time_point, Condition, Sample, Cell_type, EXP).
        Generates normalized and unnormalized frequency plots and organizes them in subfolders.
        """
        if self.runtime != 'UMAP':
            self.palette = color_palette("husl", len(self.adata.obs["pheno_leiden"].unique()))
            # Prepare the main frequency folder
            self.FREQUENCY_folder = os.path.join(self.output_folder, "BARPLOT_FREQUENCY")
            self.createdir(self.FREQUENCY_folder)

            # Create a Cluster subfolder for general cluster frequency plots
            cluster_folder = os.path.join(self.FREQUENCY_folder, "Cluster")
            self.createdir(cluster_folder)

            # Plot normalized frequency of 'pheno_leiden' by 'Sample'
            fig, ax1 = plt.subplots(figsize=(17 / 2.54, 17 / 2.54))
            self.adata.obs.groupby("pheno_leiden")["Sample"].value_counts(normalize=True).unstack().plot.barh(
                stacked=True, legend=False, ax=ax1, color=self.palette, linewidth=0.5)
            ax1.set_xlabel("Percentage Frequency")
            ax1.set_ylabel("Cluster")
            ax1.grid(False)
            ax1.legend(bbox_to_anchor=(1.2, 1.0))

            # Save normalized frequency plot for 'Sample' in the Cluster subfolder
            fig.savefig(f"{cluster_folder}/Cluster_Frequency_Normalized_BarPlot.pdf", dpi=self.dpi, bbox_inches='tight')
            fig.savefig(f"{cluster_folder}/Cluster_Frequency_Normalized_BarPlot.svg", dpi=self.dpi, bbox_inches='tight')

            # Plot normalized frequency for each feature in `feattoplot`
            for feat in self.feattoplot:
                if feat != "cluster" and self.adata.obs[feat].nunique() > 1:
                    # Create a subfolder for each feature within the frequency folder
                    feature_folder = os.path.join(self.FREQUENCY_folder, feat)
                    self.createdir(feature_folder)

                    # Plot normalized frequency for the feature
                    fig, ax3 = plt.subplots(figsize=(17 / 2.54, 17 / 2.54))
                    self.adata.obs.groupby(feat)["pheno_leiden"].value_counts(normalize=True).unstack().plot.barh(
                        stacked=True, legend=False, ax=ax3, color=self.palette, fontsize=5, linewidth=0.2)
                    ax3.set_xlabel("Cluster Percentage Frequency")
                    ax3.set_ylabel(feat)
                    ax3.grid(False)
                    ax3.legend(bbox_to_anchor=(1.2, 1.0))

                    # Save feature-specific plot in its respective subfolder with a clearer name
                    fig.savefig(f"{feature_folder}/{feat}_Cluster_Frequency_Normalized_BarPlot.pdf", dpi=self.dpi,
                                bbox_inches='tight')

            # Plot unnormalized frequency of 'pheno_leiden' by 'Sample' in the Cluster subfolder
            fig, ax2 = plt.subplots(figsize=(17 / 2.54, 17 / 2.54))
            self.adata.obs.groupby("pheno_leiden")["Sample"].value_counts(normalize=False).unstack().plot.barh(
                stacked=True, legend=False, ax=ax2, color=self.palette, linewidth=0.5)
            ax2.set_xlabel("Relative Frequency")
            ax2.set_ylabel("Cluster")
            ax2.grid(False)
            ax2.legend(bbox_to_anchor=(1.2, 1.0), fontsize=12, frameon=False)

            # Save unnormalized frequency plot
            fig.savefig(f"{cluster_folder}/Cluster_Frequency_Unnormalized_BarPlot.pdf", dpi=self.dpi,
                        bbox_inches='tight')
            fig.savefig(f"{cluster_folder}/Cluster_Frequency_Unnormalized_BarPlot.svg", dpi=self.dpi,
                        bbox_inches='tight')

            # Now, create bar plots with dendrograms for each variable in `feattoplot`
            for group_col in self.feattoplot:
                if group_col == "cluster" or self.adata.obs[group_col].nunique() <= 1:
                    continue  # Skip if there is only one unique value in group_col

                # Compute frequencies for each combination of group_col and pheno_leiden
                df = self.adata.obs.groupby([group_col, "pheno_leiden"]).size().unstack(fill_value=0)
                df = df.divide(df.sum(axis=1), axis=0) * 100  # Normalize to percentage
                df.replace([np.inf, -np.inf], np.nan, inplace=True)
                df.fillna(0, inplace=True)

                # Plot bar plot with hierarchical clustering for each combination
                fig, (ax_dendro, ax_bar) = plt.subplots(1, 2, constrained_layout=True, figsize=(20, 10))

                # Check if df is non-empty and has valid data
                if not df.empty and np.isfinite(df.values).all():
                    # Perform hierarchical clustering and plot dendrogram
                    Z = linkage(df, method='ward', optimal_ordering=True)
                    dn = dendrogram(Z, get_leaves=True, orientation='left', labels=df.index, no_plot=True)
                    dendrogram(Z, get_leaves=True, orientation='left', labels=df.index,
                               color_threshold=0, above_threshold_color='k', ax=ax_dendro)
                    df.loc[dn['ivl']].plot.barh(stacked=True, ax=ax_bar, color=self.palette, legend=False,
                                                linewidth=0.2)

                    # Adjust plot details
                    ax_dendro.set(yticklabels=[], xticklabels=[])
                    ax_dendro.grid(False)
                    ax_bar.tick_params(left=False)
                    ax_bar.grid(False)
                    ax_dendro.axis('off')
                    ax_bar.set_ylabel(" ")
                    ax_bar.set_xlabel("Percentage Frequency")
                    ax_bar.legend(bbox_to_anchor=(1.2, 1.0), title='Cluster', fontsize=12, frameon=False)
                    ax_bar.spines['top'].set_visible(False)
                    ax_bar.spines['right'].set_visible(False)
                    ax_bar.spines['left'].set_visible(False)
                else:
                    # Handle empty data case
                    ax_dendro.text(0.5, 0.5, f'No data available for {group_col}', ha='center', va='center',
                                   fontsize=12)
                    ax_bar.text(0.5, 0.5, f'No data available for {group_col}', ha='center', va='center', fontsize=12)

                # Create subfolder for each group_col and save the dendrogram plot
                group_folder = os.path.join(self.FREQUENCY_folder, group_col)
                os.makedirs(group_folder, exist_ok=True)
                fig.savefig(os.path.join(group_folder, f"{group_col}_Frequency_Dendrogram_BarPlot.pdf"),
                            dpi=self.dpi, bbox_inches='tight', format="pdf")
        else:
            pass  # Do nothing if runtime is 'UMAP'

    def plot_cell_clusters(self):
        """
        Plot the cell clusters on the UMAP projection.
        Returns: A PDF file with cell clusters plotted.
        """
        if self.runtime == 'Full':
            self.subsample_adata_plotting()
            self.adata_downsampled.obs['Clustering'] = self.adata_downsampled.obs['pheno_leiden'].astype(str)
            self.umap = pd.DataFrame(self.adata_downsampled.obsm['X_umap'], index=self.adata_downsampled.obs_names)
            clusters = self.adata_downsampled.obs['pheno_leiden']
            tsne = self.umap.copy()
            tsne.columns = ['x', 'y']

            # Cluster colors
            n_clusters = len(set(clusters))
            cluster_colors = pd.Series(
                sns.color_palette(self.palette, n_clusters), index=set(clusters)
            )

            # Set up figure
            n_cols = 6
            n_rows = int(np.ceil(n_clusters / n_cols))
            fig = plt.figure(figsize=[2 * n_cols, 2 * (n_rows + 2)], dpi=300)
            gs = plt.GridSpec(
                n_rows + 2, n_cols, height_ratios=np.append([0.75, 0.75], np.repeat(1, n_rows))
            )

            # Clusters
            ax = plt.subplot(gs[0:2, 2:4])
            ax.scatter(tsne["x"], tsne["y"], s=6, color=cluster_colors[clusters[tsne.index]])
            ax.set_axis_off()

            # Branch probabilities
            for i, cluster in enumerate(set(clusters)):
                row = int(np.floor(i / n_cols))
                ax = plt.subplot(gs[row + 2, i % n_cols])
                ax.scatter(tsne.loc[:, "x"], tsne.loc[:, "y"], s=3, color="lightgrey")
                cells = clusters.index[clusters == cluster]
                ax.scatter(
                    tsne.loc[cells, "x"],
                    tsne.loc[cells, "y"],
                    s=3,
                    color=cluster_colors[cluster],
                )
                ax.set_axis_off()
                ax.set_title(cluster, fontsize=10)
            fig.tight_layout()
            if self.dimensionality_reduction.lower() == "umap":
                fig.savefig("/".join([self.UMAP_subfolder, ".".join(["umapCELL_clusters_all", "pdf"])]))
            elif self.dimensionality_reduction.lower() == "pacmap":
                fig.savefig("/".join([self.PACMAP_subfolder, ".".join(["pacmapCELL_clusters_all", "pdf"])]))
            plt.close(fig)
        else:
            pass

    def plot_cell_obs(self):
        """
        Plot UMAP projections with cell-type information overlayed.
        Returns: UMAP plots saved in the specified format.
        """
        if self.runtime == "Full":
            if self.dimensionality_reduction.lower() == "umap":
                self.subfolder3 = "/".join([self.UMAP_folder, "UMAP_cluster_and_features_combined"])
            elif self.dimensionality_reduction.lower() == "pacmap":
                self.subfolder3 = "/".join([self.PACMAP_folder, "PACMAP_cluster_and_features_combined"])

            self.createdir(self.subfolder3)
            sc.settings.figdir = self.subfolder3
            if self.runtime != 'Clustering':
                for _ in self.feattoplot:
                    if _ in ["cluster","Sample"]:
                        continue
                    if len(self.adata.obs[_].unique()) > 1:
                        sc.pl.umap(self.adata_downsampled,palette=self.palette,
                                   color=['Clustering', _],
                                   show=False,
                                   layer="scaled01",
                                   legend_fontoutline=1, frameon=False,
                                   na_in_legend=False, s=self.dotsize, cmap='turbo',
                                   save=".".join(["".join([str(self.tool), _ + "_ALL"]), "pdf"])
                                   )
                    else:
                        continue
            else:
                pass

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

        # Additional plotting for 'Full' runtime
        if self.runtime == 'Full':
            self.palette = color_palette("husl", len(self.adata.obs["pheno_leiden"].unique()))
            self.plot_pacmap_cluster()
            # Scale and plot expression PACMAPs
            self.scale_data_and_plot_expression_pacmap()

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
        sc.pl.umap(self.adata, color="pheno_leiden", title="PACMAP Plot", palette=self.palette,
                   legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                   save=f"{self.dimensionality_reduction.lower()}_cluster_{self.tool}.pdf")

        sc.pl.umap(self.adata, color="pheno_leiden", title="PACMAP Plot", palette=self.palette,
                   legend_loc='on data', legend_fontoutline=4, show=False, frameon=False,na_in_legend=False,
                   s=self.dotsize, save=f"{self.dimensionality_reduction.lower()}_cluster_legend_on_data_{self.tool}.pdf")

    def plot_features_pacmap(self):
        """Plots PACMAPs for each feature in feattoplot (except 'cluster')."""
        for feature in self.feattoplot:
            if feature == "cluster" or len(self.adata.obs[feature].unique()) <= 1:
                continue
            sc.pl.umap(self.adata, color=feature, title="PACMAP Plot", legend_fontoutline=2,
                       show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                       save=f"{self.tool}_{feature}_{self.dimensionality_reduction.lower()}.pdf")

    def plot_feature_groups_pacmap(self):
        """Plots grouped PACMAPs for each feature in feattoplot, highlighting unique categories."""
        for feature in self.feattoplot:
            if feature == "cluster" or len(self.adata.obs[feature].unique()) <= 1:
                continue
            for group in self.adata.obs[feature].unique():
                sc.pl.umap(self.adata, color=feature, groups=[group], title="PACMAP Plot",
                           legend_fontoutline=2, show=False, frameon=False, s=self.dotsize,na_in_legend=False,
                           save=f"{feature}_{group}_{self.dimensionality_reduction.lower()}.pdf")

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

    def plot_pca(self):
        """
        Function to perform PCA on aggregated data by features specified in self.feattoplot,
        color-coded by each feature and with a legend.
        Returns: PCA plot showing the distribution of samples based on principal components.
        """
        features_to_plot = self.feattoplot
        pca_folder = os.path.join(self.output_folder, "PCA")
        self.createdir(pca_folder)

        for feature in features_to_plot:
            # Ensure the feature is present in obs
            if feature not in self.adata.obs.columns:
                print(f"Skipping PCA for {feature} as it is not in adata.obs.")
                continue
            if feature=="cluster":
                continue

            # Convert adata to a DataFrame for easier manipulation
            data_df = pd.DataFrame(self.adata.X.toarray() if hasattr(self.adata.X, 'toarray') else self.adata.X,
                                   index=self.adata.obs.index, columns=self.adata.var_names)

            # Add the feature column to the DataFrame
            data_df[feature] = self.adata.obs[feature]

            # Group data by the specified feature and calculate the mean
            grouped_data = data_df.groupby(feature).mean()

            # Check if there are at least two rows in grouped_data to perform PCA
            if grouped_data.shape[0] < 2:
                print(f"Skipping PCA for {feature} as there is only one group.")
                continue

            # Perform PCA
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(grouped_data)

            # Create a DataFrame for PCA results
            pca_df = pd.DataFrame(pca_result, columns=['PC1', 'PC2'])
            pca_df[feature] = grouped_data.index

            # Define colors for each category in the feature
            unique_categories = pca_df[feature].unique()
            # colors = plt.cm.get_cmap('tab10', len(unique_categories))
            colors = sns.color_palette("husl", len(unique_categories))

            # Plotting the PCA result
            plt.figure(figsize=(8, 6))
            for i, category in enumerate(unique_categories):
                category_data = pca_df[pca_df[feature] == category]
                plt.scatter(category_data['PC1'], category_data['PC2'], label=str(category),
                            color=colors[i], alpha=0.7, s=50)

            plt.title(f'PCA of Bulk Aggregated Data by {feature}')
            plt.xlabel('Principal Component 1')
            plt.ylabel('Principal Component 2')
            plt.legend(title=feature, bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(False)

            # Save the plot as PDF
            plt.savefig(os.path.join(pca_folder, f"PCA_{feature}.pdf"), dpi=self.dpi, bbox_inches='tight', format="pdf")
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
