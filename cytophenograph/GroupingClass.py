import os
import pandas as pd
import fcsy
from .utility.LogClass import LoggerSetup
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)


class Grouping:
    def __init__(self, adata, output_folder, tool, listfeature, analysis_name, runtime):
        self.adata = adata
        self.output_folder = output_folder
        self.tool = tool
        self.analysis_name = analysis_name
        self.runtime = runtime
        self.adata_original = adata.raw.to_adata()  # Back up of original data
        self.log = LoggerSetup.setup_logging()
        self.listfeature = listfeature
        warnings.filterwarnings("ignore")

    def rungrouping(self):
        """
        Executes the grouping by cluster and grouping by sample methods sequentially.

        This function serves as a wrapper to perform both groupbycluster and groupbysample
        methods in a single call. It ensures that data is grouped and exported based on
        clusters and samples, using the specifications defined in the respective methods.
        """
        self.log.info("Starting grouping process...")

        # Perform grouping by cluster
        if self.runtime in ['Full', 'Clustering']:
            self.log.info("Grouping data by cluster...")
            self.groupbycluster()

        # Perform grouping by sample
        self.log.info("Grouping data by sample...")
        self.groupbysample()

    def createdir(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def export_data(self, data, output_folder, filename):
        """
        Exports data to CSV and FCS formats within respective subfolders.

        Parameters:
        - data: pd.DataFrame, the data to export.
        - output_folder: str, the main folder where subfolders 'CSV' and 'FCS' will be created.
        - filename: str, the base name for the output files.
        """
        # Create CSV and FCS subdirectories within the output folder
        csv_folder = os.path.join(output_folder, "CSV")
        fcs_folder = os.path.join(output_folder, "FCS")
        os.makedirs(csv_folder, exist_ok=True)
        os.makedirs(fcs_folder, exist_ok=True)

        # Export to CSV
        csv_path = os.path.join(csv_folder, f"{filename}.csv")
        data.to_csv(csv_path, header=True, index=False)

        # Export to FCS
        fcs_path = os.path.join(fcs_folder, f"{filename}.fcs")
        fcsy.write_fcs(data, fcs_path)

    def groupbycluster(self):
        """
        Groups data by cluster and exports each cluster's data to CSV and FCS files in separate subfolders.
        """
        # Set up main output directory for clusters
        cluster_output_path = os.path.join(self.output_folder, f"Cluster{self.tool}")
        self.createdir(cluster_output_path)

        # Ensure cluster column is treated as integers
        self.adata_original.obs['cluster'] = self.adata_original.obs['cluster'].astype(int)

        for cluster in self.adata_original.obs['cluster'].unique():
            # Filter data by cluster and convert to integer format
            self.tmp = self.adata_original[self.adata_original.obs['cluster'] == cluster].to_df().astype(int)

            # Add UMAP coordinates if required
            if self.runtime == 'Full':
                umap_df = pd.DataFrame(self.adata_original.obsm['X_umap'], index=self.adata_original.obs_names,
                                       columns=['UMAP_1', 'UMAP_2'])
                self.tmp = pd.merge(self.tmp, umap_df, left_index=True, right_index=True)

            # Add cluster label as a column
            self.tmp[self.tool] = cluster

            # Export data for the current cluster to CSV and FCS formats in respective subfolders
            self.export_data(self.tmp, cluster_output_path, f"{self.analysis_name}_Cluster_{cluster}")

    def groupbysample(self):
        """
        Groups data by sample and exports each sample's data to CSV and FCS files in separate subfolders.
        """
        # Set up main output directory for samples
        sample_output_path = os.path.join(self.output_folder, f"Sample{self.tool}")
        self.createdir(sample_output_path)

        # Prepare data with 'Sample' as index and ensure integer values
        self.tmp = self.adata_original.to_df().astype(int)
        self.tmp.set_index(self.adata.obs['Sample'], inplace=True)

        # Add clustering data if available
        if self.runtime != 'UMAP':
            self.adata_original.obs['cluster'] = self.adata_original.obs['cluster'].astype(int)
            cluster_frequency_path = os.path.join(self.output_folder, f"ClusterFrequency{self.tool}")
            self.createdir(cluster_frequency_path)

        # Add UMAP coordinates if required
        if self.runtime != 'Clustering':
            self.tmp['UMAP_1'] = self.adata_original.obsm['X_umap'][:, 0]
            self.tmp['UMAP_2'] = self.adata_original.obsm['X_umap'][:, 1]

        # Add cluster labels to data and export
        if self.runtime != 'UMAP':
            self.tmp[self.tool] = self.adata_original.obs['cluster'].values
            self.tmp['cluster'] = self.adata_original.obs['cluster'].values
            unique_filenames = self.adata_original.obs['Sample'].unique()
            unique_clusters = self.adata_original.obs['cluster'].unique()
            self._generate_cluster_frequency_and_count(unique_clusters)

            # Export data for each sample to CSV and FCS formats in respective subfolders
            del self.tmp['cluster']
            for filename in unique_filenames:
                sample_data = self.tmp.loc[self.tmp.index == filename]
                self.export_data(sample_data, sample_output_path, f"{filename}_{self.analysis_name}")
        else:
            # Handle export without clustering if runtime is 'UMAP'
            self._export_samples_without_clustering()

    def _export_samples_without_clustering(self):
        unique_filenames = self.adata_original.obs['Sample'].unique()
        sample_output_path = os.path.join(self.output_folder, f"Sample{self.tool}")
        for filename in unique_filenames:
            sample_data = self.tmp.loc[self.tmp.index == filename]
            self.export_data(sample_data, sample_output_path, f"{filename}_{self.analysis_name}")

    def generate_balloon_plot(self):
        """
        Generates a balloon plot of features with hierarchical clustering if the number of features is > 1 and < 20.
        """
        # Check if the number of features meets the criteria
        if not (1 < len(self.listfeature) < 20):
            self.log.info(
                "Skipping balloon plot generation as the number of features is not within the required range (1 < features < 20).")
            return  # Exit the function if the condition is not met

        self.log.info("Generating and saving balloon plot Feature.")
        self._folder = "/".join([self.output_folder, "Dotplot"])
        self.createdir(self._folder)
        sns.set_style(style='white')
        self.listfeature.append('cluster')

        for feature in self.listfeature:
            if self.adata.obs[feature].nunique() > 1:
                cluster_col = feature
                # Extracting the data for the specified layer and cluster column
                data = pd.DataFrame(self.adata.layers['raw_value'], columns=self.adata.var_names,
                                    index=self.adata.obs_names)
                clusters = self.adata.obs[cluster_col]

                # Aggregating the data by cluster, calculating the median for each cluster
                cluster_data = data.groupby(clusters).median()

                # Normalizing frequency data for bubble sizes
                freq_data = cluster_data / 10
                freq_data = freq_data.stack().reset_index()
                freq_data.columns = ['Cluster', 'Markers', 'Frequency']

                # Get MFI values separately to merge with frequency data
                mfi_data = cluster_data.stack().reset_index()
                mfi_data.columns = ['Cluster', 'Markers', 'Value']

                # Merge MFI values into frequency data for plotting
                plot_data = freq_data.merge(mfi_data, on=['Cluster', 'Markers'])

                # Apply hierarchical clustering with Ward's method
                row_linkage = linkage(cluster_data, method='ward')
                ordered_row_idx = leaves_list(row_linkage)
                ordered_data = cluster_data.iloc[ordered_row_idx, :]

                # Set up a grid for the row dendrogram and main balloon plot
                fig = plt.figure(figsize=(15, 15))
                gs = GridSpec(3, 3, width_ratios=[0.2, 0.8, 0.05], height_ratios=[0.2, 0.8, 0.05])

                # Row dendrogram (left side)
                ax_row_dendro = fig.add_subplot(gs[1, 0])
                dendrogram(row_linkage, orientation='left', ax=ax_row_dendro, color_threshold=0,
                           above_threshold_color='black')
                ax_row_dendro.axis('off')

                # Balloon plot with clustered axes
                ax = fig.add_subplot(gs[1, 1])
                bubble_sizes = plot_data['Frequency'] * 100  # Adjust size scaling factor as needed

                # Scatter plot for balloons with clustered and reordered axes
                scatter = sns.scatterplot(
                    data=plot_data,
                    x='Markers',  # Features on x-axis
                    y='Cluster',  # Clusters on y-axis
                    size='Frequency',
                    sizes=(20, 300),  # Adjust sizes for better visualization
                    hue='Value',
                    palette="Blues",  # Using the "Blues" colormap
                    legend=False,
                    ax=ax
                )

                # Remove frame (spines) and X/Y ticks
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_visible(False)
                ax.spines['bottom'].set_visible(False)
                ax.set_xticks([])  # Remove X ticks
                ax.set_yticks([])  # Remove Y ticks
                ax.tick_params(bottom=False)
                ax.tick_params(left=False)

                # Set tick labels based on reordered data, ensuring alignment with axis ticks
                ax.set_xticks(range(len(ordered_data.columns)))  # Set X ticks for features
                ax.set_xticklabels(ordered_data.columns, rotation=90)  # Features on X-axis
                ax.set_yticks(range(len(ordered_data.index)))  # Set Y ticks for clusters
                ax.set_yticklabels(ordered_data.index.tolist(), rotation=0)  # Clusters on Y-axis
                ax.set_title(f"Balloon Plot of {cluster_col}")
                ax.set_ylabel(" ")

                # Create a smaller color bar for the MFI values linked to the current axis
                norm = plt.Normalize(vmin=plot_data['Value'].min(), vmax=plot_data['Value'].max())
                sm = plt.cm.ScalarMappable(cmap="Blues", norm=norm)
                sm.set_array([])  # empty array for colorbar scaling
                fig.colorbar(sm, ax=ax, label='MFI Value', orientation='vertical', fraction=0.03, pad=0.02)

                # Add a custom legend for dot sizes (Frequency) without a border
                for size in [0.1, 0.3, 0.5, 0.8]:  # Example frequencies
                    ax.scatter([], [], s=size * 100, color="black", alpha=0.7, label=f"Freq: {int(size * 100)}%")
                ax.legend(title="Dot Size (Frequency)", loc="upper left", bbox_to_anchor=(0.95, 1), frameon=False)

                plt.tight_layout()
                # Save the plot as PDF in the specified folder
                plot_path = "/".join([self._folder, f"BalloonPlot_{feature}.pdf"])
                plt.savefig(plot_path, format='pdf')
                plt.close()

    def _generate_cluster_frequency_and_count(self, unique_clusters):
        """
        Generates and exports frequency and count data for specified features across clusters.

        This method calculates absolute and relative frequencies of observations within clusters
        for each feature in `self.listfeature`, provided the feature has more than one unique value.
        Results are saved as Excel files within a directory structure that categorizes data by feature
        and stores both the absolute counts and percentages.

        Parameters
        ----------
        unique_clusters : list or array-like
            A list or array containing the unique cluster identifiers to be analyzed. Used to define
            the range of clusters for indexing the output dataframes.

        Workflow
        --------
        1. Initialize empty dataframes `df_absolute` and `df_relative` to store the results.
        2. Iterate through `self.listfeature` (appending 'Sample' to the list for consistency).
        3. For each feature:
           - If it exists in `self.adata.obs` and has more than one unique value:
             a. Compute absolute and relative counts of observations per cluster.
             b. Reindex results to match the full range of clusters.
             c. Create a directory structure for storing the results, organized by feature.
             d. Save both absolute frequencies and percentages in an Excel file.

        Output
        ------
        Excel files in the following structure:
            - ClusterFrequency[Tool]/[Feature]/[Feature]_ClusterData.xlsx

        Notes
        -----
        - Absolute counts are calculated by counting occurrences of each feature value within each cluster.
        - Relative frequencies are computed as percentages of total counts within each feature and cluster.
        - The feature dataframes are aligned to the range of clusters for consistency.
        """
        df_absolute = pd.DataFrame(index=range(min(unique_clusters), max(unique_clusters) + 1))
        df_relative = pd.DataFrame(index=df_absolute.index)
        self.listfeature.append('Sample')

        for feature in self.listfeature:
            # Check if feature is in adata.obs columns and has more than one unique value
            if feature in self.adata.obs.columns and self.adata.obs[feature].nunique() > 1:
                df_feature_absolute = pd.DataFrame(index=range(min(unique_clusters), max(unique_clusters) + 1))
                df_feature_relative = pd.DataFrame(index=df_feature_absolute.index)

                # Calculate absolute counts
                abs_counts = (
                    self.adata.obs.groupby('cluster')[feature]
                    .value_counts()
                    .reset_index(name='count')
                    .pivot(index='cluster', columns=feature, values='count')
                )

                # Ensure all clusters and features are represented in the data
                abs_counts = abs_counts.reindex(df_feature_absolute.index, fill_value=0)

                # Calculate relative counts by normalizing each column to sum to 100%
                rel_counts = abs_counts.div(abs_counts.sum(axis=0), axis=1) * 100
                rel_counts = rel_counts.reindex(df_feature_relative.index, fill_value=0)

                # Update feature-specific absolute and relative dataframes
                df_feature_absolute = abs_counts
                df_feature_relative = rel_counts
                df_feature_absolute.index.name = 'Cluster'
                df_feature_relative.index.name = 'Cluster'

                # Directory and file paths for saving
                feature_frequency_path = os.path.join(self.output_folder, f"ClusterFrequency{self.tool}", feature)
                self.createdir(feature_frequency_path)

                # Save both dataframes to an Excel file
                with pd.ExcelWriter(os.path.join(feature_frequency_path, f"{feature}_ClusterData.xlsx")) as writer:
                    df_feature_absolute.to_excel(writer, sheet_name='TotalCounts')
                    df_feature_relative.to_excel(writer, sheet_name='TotalPercentage')



