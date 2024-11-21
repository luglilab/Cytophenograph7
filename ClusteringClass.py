import subprocess
import pandas as pd
from sklearn.preprocessing import StandardScaler
import scanpy as sc
import scanpy.external as sce
import umap
import pacmap
import flowsom as fs
import pyVIA.core as via
import anndata as ad
from LogClass import LoggerSetup
import warnings
import shap
import fasttreeshap
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

warnings.filterwarnings("ignore")

class Clustering:
    """
    A class responsible for performing clustering on single-cell data using different methods.
    """

    def __init__(self, adata, output_folder, method, k_coef, knn, resolution, maxclus, thread, runtime, batchcov, batch,
                 root_user, fnull, path_cycombine,
                 markertoinclude, marker_array, dimensionality_reduction="UMAP",
                 MN_ratio=0.5, FP_ratio=2.0,spread=1.0,mindist=0.5):
        """
        Initialize the Clustering class with the given parameters.

        :param adata: AnnData object containing the data.
        :param output_folder: Output folder for temporary files.
        :param method: Clustering method to use ('phenograph', 'flowsom', or 'via').
        :param k_coef: Number of nearest neighbors for Phenograph clustering.
        :param knn: Number of K-Nearest Neighbors for VIA clustering.
        :param resolution: Resolution parameter for VIA clustering.
        :param maxclus: Maximum number of clusters for meta-clustering.
        :param thread: Number of threads to use for clustering.
        :param runtime: Runtime option ('Full' or 'Clustering').
        :param batchcov: Batch covariate for correction.
        :param root_user: Root user for VIA clustering.
        :param fnull: File object for null output redirection.
        :param path_cycombine: Path to the R script for batch correction.
        :param dimensionality_reduction: Method for dimensionality reduction ('UMAP' or 'PACMAP').
        """
        self.adata = adata
        self.output_folder = output_folder
        self.method = method
        self.k_coef = k_coef
        self.knn = knn
        self.resolution = resolution
        self.maxclus = maxclus
        self.thread = thread
        self.runtime = runtime
        self.batchcov = batchcov
        self.batchbool = batch
        self.root_user = root_user
        self.fnull = fnull
        self.path_cycombine = path_cycombine
        self.markertoinclude = markertoinclude
        self.marker_array = marker_array
        self.dimensionality_reduction = dimensionality_reduction
        self.log = LoggerSetup.setup_logging()
        self.MN_ratio = MN_ratio
        self.FP_ratio = FP_ratio
        self.spread = spread
        self.mindist = mindist

    sc.settings.verbosity = 0

    def runclustering(self):
        """
        Executes clustering analysis on the dataset using the specified method ('phenograph', 'flowsom', or 'via').
        :return: Updated AnnData object with clustering results.
        """
        self.log.info("PART 2: Clustering Analysis")
        self.log.info(f"Using {self.method.capitalize()} for clustering.")

        # Log markers used and excluded for clustering
        self._log_markers()

        # Backup the original AnnData object
        self.adataback = self.adata.copy()

        # Subset and prepare data
        self._prepare_data()

        # Perform batch correction if specified
        if self.batchbool:
            self._batch_correction()

        # Standardize the dataset

        self.adata.X = StandardScaler().fit_transform(self.adata.X)

        # Perform dimensionality reduction if required
        if self.runtime in ['Full', 'UMAP']:
            self.log.info("Performing dimensionality reduction...")
            self._run_dimensionality_reduction()

        # Execute clustering if required
        if self.runtime in ['Full', 'Clustering']:
            self.log.info("Running clustering algorithm...")
            self._execute_clustering()

        # Update AnnData with clustering results
        self._update_results()

        self.log.info("Clustering analysis complete.")
        return self.adata

    def _execute_clustering(self):
        """
        Executes the clustering algorithm based on the specified method.
        """
        if self.method.lower() == 'phenograph':
            self._run_phenograph()
        elif self.method.lower() == 'flowsom':
            self._run_flowsom()
        elif self.method.lower() == 'via':
            self._run_via()
        else:
            raise ValueError(f"Unsupported clustering method: {self.method}")

    def _run_dimensionality_reduction(self):
        """Runs the specified dimensionality reduction method on the data."""
        if self.dimensionality_reduction.lower() == "umap":
            self.log.info("Running UMAP dimensionality reduction.")
            self.adata.obsm['X_umap'] = umap.UMAP(n_neighbors=15,                # Increased to capture broader local structures in dense data.
                                                    metric='euclidean',            # Default; consider 'cosine' or 'correlation' for high-dimensional spaces.
                                                    min_dist=self.mindist,                  # Moderately spaced clusters to preserve global structure.
                                                    spread=self.spread,                    # Balance the scale of embedding; keep default unless specific tuning is needed.
                                                    learning_rate=1.0,             # Default is often effective for flow cytometry data.
                                                    init='spectral',               # Spectral initialization helps maintain global relationships.
                                                    n_epochs=400,                  # Sufficient epochs to ensure convergence.
                                                    low_memory=True,               # Useful for high-dimensional, large datasets.
                                                    n_jobs=self.thread,                     # Utilize all available cores for efficiency.
                                                    set_op_mix_ratio=0.8,          # Adjusts the tradeoff between local and global connectivity.
                                                    repulsion_strength=1.2,        # Increased to emphasize separation between clusters.
                                                    negative_sample_rate=10,       # Higher rate to improve separation in dense datasets.
                                                    target_metric='categorical',   # Helps preserve category relationships if labels are available.
                                                    target_weight=0.7,             # Emphasizes supervised relationships in embedding if labels are used.
                                                    densmap=True,                  # Enable density preservation to improve cluster distinction.
                                                    dens_lambda=1.0,               # Reduces sensitivity to density variations, balancing global/local patterns.
                                                    verbose=False).fit_transform(self.adata.X)
        elif self.dimensionality_reduction.lower() == "pacmap":
            self.log.info("Running PaCMAP dimensionality reduction.")
            pacmap_reducer = pacmap.PaCMAP(n_components=2,              # Standard for visualization; adjust if embedding into higher dimensions.
                                           n_neighbors=15,              # Larger neighborhood to capture broader relationships in dense data.
                                           MN_ratio=self.MN_ratio,                # Higher emphasis on preserving medium-neighbor distances.
                                           FP_ratio=self.FP_ratio,                # Moderate focus on false-positive correction to balance global structure.
                                           distance='euclidean',        # Default for flow cytometry; consider 'cosine' or 'correlation' for alternatives.
                                           lr=0.5,                      # Lower learning rate for smoother convergence in noisy data.
                                           num_iters=1000,              # Increased iterations to ensure convergence in high-dimensional data.
                                           verbose=False,                # Enable logging to monitor progress.
                                           apply_pca=True,              # Enable PCA preprocessing to reduce noise and computational overhead.
                                           intermediate=False,          # Turn off intermediate embeddings unless detailed inspection is needed.
                                           random_state=42,             # Ensure reproducibility.
                                           save_tree=False)              # Disable tree saving unless needed for debugging or reuse.
            self.adata.obsm['X_umap'] = pacmap_reducer.fit_transform(self.adata.X)
        else:
            raise ValueError(f"Unsupported dimensionality reduction method: {self.dimensionality_reduction}")

    def _createdir(self, directory):
        """
        Helper function to create a directory if it doesn't exist.
        :param directory: The path of the directory to create.
        """
        if not os.path.exists(directory):
            os.makedirs(directory)

    def _log_markers(self):
        """Logs markers used and excluded for clustering."""
        self.log.info(f"Markers used for {self.method.capitalize()} clustering:")
        for marker in self.markertoinclude:
            self.log.info(f" + {marker}")

        if self.marker_array:
            self.log.info(f"Markers excluded from {self.method.capitalize()} clustering:")
            for marker in self.marker_array:
                self.log.info(f" - {marker}")

    def _prepare_data(self):
        """Subsets AnnData, adds an index column, and saves data for batch correction."""
        self.adata.raw = self.adata
        self.adata.var['highly_variable'] = False
        self.adata.var.loc[self.markertoinclude, 'highly_variable'] = True
        self.adata = self.adata[:, self.adata.var.highly_variable]
        self.adata.var['n'] = range(len(self.adata.var))
        data_df = self.adata.to_df()
        data_df['batch'] = self.adata.obs[self.batchcov]
        data_df.to_csv(f"{self.output_folder}/tmp.csv", index=False)

    def _batch_correction(self):
        """Performs batch correction using an external R script."""
        self.log.info("Performs batch correction using cyCombine")
        subprocess.check_call(
            ['Rscript', '--vanilla', self.path_cycombine, f"{self.output_folder}/tmp.csv", self.output_folder,
             str(10), str(self.adata.shape[1])],
            stdout=self.fnull, stderr=self.fnull
        )
        corrected_csv_path = f"{self.output_folder}/corrected_data.csv"
        corrected_data = pd.read_csv(corrected_csv_path).drop(columns=["id", "label", "batch"])
        self.adatacorrected = ad.AnnData(corrected_data)
        self.adata.X = self.adatacorrected.X

    def _run_phenograph(self):
        """Executes Phenograph clustering."""
        self.log.info("Running Phenograph clustering.")
        self.communities, self.graph, self.Q = sce.tl.phenograph(
            self.adata.X,
            k=int(self.k_coef),
            seed=42,
            clustering_algo="leiden",
            directed=True,
            primary_metric="euclidean",
            q_tol=0.05,
            prune=False,
            min_cluster_size=1,
            n_jobs=int(self.thread)
        )

    def _run_flowsom(self):
        """Executes FlowSOM clustering."""
        self.log.info("Running FlowSOM clustering.")
        fsom = fs.FlowSOM(
            self.adata, cols_to_use=list(range(len(self.adata.var))),
            xdim=10, ydim=10, n_clusters=self.maxclus, seed=42
        )
        self.communities = fsom.metacluster_labels

    def _run_via(self):
        """Executes VIA clustering."""
        self.log.info("Running VIA clustering.")
        p = via.VIA(
            self.adata.X, random_seed=42, knn=int(self.knn), root_user=self.root_user,
            jac_weighted_edges=False, distance='l2',
            small_pop=10, resolution_parameter=self.resolution, num_threads=int(self.thread)
        )
        p.run_VIA()
        self.communities = p.labels

    def _update_results(self):
        """
        Updates the AnnData object with clustering results and UMAP coordinates.
        Modifies both the main `adata` and its backup `adataback` based on the runtime mode.
        """
        # Update clustering results for 'Full' and 'Clustering' runtimes
        if self.runtime in ['Full', 'Clustering']:
            cluster_categories = pd.Categorical(self.communities)
            self.adata.obs['pheno_leiden'] = cluster_categories
            self.adata.obs['cluster'] = cluster_categories

            self.adataback.obs['pheno_leiden'] = cluster_categories
            self.adataback.obs['cluster'] = cluster_categories

        # Update UMAP coordinates for 'Full' and 'UMAP' runtimes
        if self.runtime in ['Full', 'UMAP']:
            if 'X_umap' in self.adata.obsm:
                self.adataback.obsm['X_umap'] = self.adata.obsm['X_umap']

    def subset_adata_by_cluster(self, cluster_key="pheno_leiden", fraction=0.1, random_state=42):
        """
        Subset an AnnData object to include only a fraction of cells from each cluster, with reproducibility.

        :param cluster_key: The name of the column in adata.obs that contains the cluster assignments.
        :param fraction: The fraction of cells to sample from each cluster.
        :param random_state: The seed for random number generation to ensure reproducibility.
        :return: A new AnnData object containing only the sampled cells.
        """
        np.random.seed(random_state)  # Set the random seed for reproducibility

        # Get the unique clusters
        clusters = self.adata.obs[cluster_key].unique()

        # Initialize an empty list to hold the indices of the selected cells
        selected_indices = []

        # For each cluster, randomly sample the specified fraction of cells
        for cluster in clusters:
            # Get the indices of the cells in the current cluster
            cluster_indices = self.adata.obs[self.adata.obs[cluster_key] == cluster].index.tolist()

            # Determine how many cells to sample (fraction of the cluster)
            sample_size = max(1, int(len(cluster_indices) * fraction))  # Ensure at least one cell is selected

            # Randomly sample the cells with the set seed
            sampled_indices = np.random.choice(cluster_indices, size=sample_size, replace=False)

            # Add the sampled indices to the list of selected indices
            selected_indices.extend(sampled_indices)

        # Subset the AnnData object to include only the selected cells
        self.new_adata = self.adata[selected_indices].copy()

    def run_shap_explainability(self, cell_idx=None):
        """
        Perform explainability using fasttreeshap for clustering results.
        SHAP values will be computed to explain the clusters based on the gene expression data.

        :param cell_idx: (optional) Index of the cell to plot waterfall SHAP values for. If None, a random cell will be selected.
        """
        self.log.info("Running SHAP explainability for clustering results.")
        self._folder = "/".join([self.output_folder, "Explainability"])
        self._createdir(self._folder)

        try:
            # Prepare input and target for the classifier
            X = self.new_adata.X  # Gene expression data
            y = self.new_adata.obs['pheno_leiden'].cat.codes  # Convert categorical clusters to numeric

            # Split data into training and testing sets
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

            # Train a RandomForest classifier
            print("Training RandomForest classifier for SHAP.")
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=self.thread)
            model.fit(X_train, y_train)

        except Exception as e:
            self.log.error(f"Error during model training: {e}")
            return

        try:
            # Create a fasttreeshap explainer for the model
            print("Creating fasttreeshap explainer and computing SHAP values.")
            explainer = fasttreeshap.TreeExplainer(model, algorithm='auto', n_jobs=self.thread)

            # Compute SHAP values for the test set
            shap_values = explainer.shap_values(X_test)

        except Exception as e:
            self.log.error(f"Error during SHAP value computation: {e}")
            return

        try:
            # Generate a Seaborn color palette
            num_clusters = len(self.adata.obs["pheno_leiden"].unique())
            husl_palette = sns.color_palette("husl", num_clusters)

            # Convert the Seaborn palette to a Matplotlib ListedColormap
            cmap = ListedColormap(husl_palette)

            # Get unique cluster labels in the original order from 'pheno_leiden'
            unique_clusters = self.adata.obs["pheno_leiden"].cat.categories
            #class_names = list(range(max(self.adata.obs["pheno_leiden"].unique())))  # Ensure the correct ordering of clusters
            #class_names = [str(c) for c in class_names]
            # Plot SHAP summary for all clusters with ordered class names
            # print(list(range(len(self.adata.obs["pheno_leiden"].unique()))))
            # shap.summary_plot(shap_values, X_test, plot_type="bar", color=cmap,
            #                   feature_names=self.adata.var_names,
            #                   max_display=len(self.adata.var.index),
            #                   class_names=list(range(len(self.adata.obs["pheno_leiden"].unique()))), show=False)

            # Set facecolor to white, remove grid, and save as PDF
            plt.gcf().set_facecolor('white')
            plt.gca().grid(False)  # Remove the grey grid
            plt.savefig(f"{self._folder}/shap_summary_all_clusters.pdf", format='pdf', facecolor='white')
            plt.close()

            # Save SHAP summary plots for individual clusters
            print("Saving SHAP plots for individual clusters.")
            unique_clusters = np.unique(y_test)
            for i, cluster in enumerate(unique_clusters):
                cluster_label = f"Cluster_{cluster}"  # Use actual cluster number
                shap.summary_plot(shap_values[i], X_test, feature_names=self.adata.var_names, show=False)

                # Set facecolor to white, remove grid, and save as PDF
                plt.gcf().set_facecolor('white')
                plt.gca().grid(False)  # Remove the grey grid
                plt.title(cluster_label)  # Update the title to reflect the actual cluster number
                plt.savefig(f"{self._folder}/shap_summary_{cluster_label}.pdf", format='pdf', facecolor='white')
                plt.close()

            print("SHAP explainability completed and plots saved.")

        except Exception as e:
            import traceback
            print(traceback.format_exc())
            self.log.error(f"Error during SHAP plotting or saving: {e}")
