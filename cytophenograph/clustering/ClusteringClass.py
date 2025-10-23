import warnings
import traceback
import numpy as np
import pandas as pd
import scanpy as sc
import scanpy.external as sce
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pacmap
import harmonypy as hm
import seaborn as sns
from matplotlib.colors import ListedColormap
from scipy import sparse
import shap
import fasttreeshap
# optional / external clustering libs
import flowsom as fs
import pyVIA.core as via
import os
import random
import matplotlib.pyplot as plt
random.seed(42)
np.random.seed(42)
from ..utility.LogClass import LoggerSetup

warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)


class Clustering:
    """
    A class responsible for performing clustering on single-cell/flow data using different methods.
    """

    sc.settings.verbosity = 0

    def __init__(
        self, adata, output_folder, method, k_coef, knn, resolution, maxclus, thread,
        runtime, batchcov, batch, root_user, fnull, path_cycombine,batch_method,
        markertoinclude, marker_array, dimensionality_reduction="UMAP",
        MN_ratio=0.5, FP_ratio=2.0, spread=1.0, mindist=0.5
    ):
        self.adata = adata
        self.output_folder = output_folder
        self.method = method
        self.k_coef = k_coef
        self.batch_method = batch_method
        self.knn = knn
        self.resolution = resolution
        self.maxclus = maxclus
        self.thread = thread
        self.runtime = runtime
        self.batch = batch
        self.batch_method = batch_method
        self.batchcov = batchcov
        self.batchbool = batch
        self.root_user = root_user
        self.fnull = fnull
        self.path_cycombine = path_cycombine
        self.markertoinclude = list(markertoinclude) if markertoinclude is not None else []
        self.marker_array = list(marker_array) if marker_array is not None else []
        self.dimensionality_reduction = dimensionality_reduction
        self.log = LoggerSetup.setup_logging()
        self.MN_ratio = MN_ratio
        self.FP_ratio = FP_ratio
        self.spread = spread
        self.mindist = mindist

        # will populate later
        self.adataback = None
        self.communities = None
        self.new_adata = None

        # ensure output folder exists
        self._createdir(self.output_folder)

    def runclustering(self):
        """Run the full pipeline (prep -> (optional batch) -> scale -> DR -> clustering -> update results)."""
        self.log.warning("PART 2")
        self.log.info(f"Using {self.method.capitalize()} for clustering.")
        self._log_markers()
        # backup AnnData
        self.adataback = self.adata.copy()
        # subset to requested markers (robust)
        self._prepare_data()
        # optional batch correction
        if self.batchbool:
            self._batch_correction()
        # standardize X
        #self._standardize_X()
        # Dimensionality reduction
        if self.runtime in ['Full', 'UMAP']:
            self.log.info("Performing dimensionality reduction…")
            self._run_dimensionality_reduction()
        # Clustering
        if self.runtime in ['Full', 'Clustering']:
            self.log.info("Running clustering algorithm…")
            self._execute_clustering()
        # write results back to both objects
        self._update_results()
        self.log.info("Clustering analysis complete.")
        return self.adata

    # ---------- helpers ----------

    def _createdir(self, directory):
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

    def _log_markers(self):
        if self.markertoinclude:
            self.log.info(f"Markers used for {self.method.capitalize()} clustering:")
            for m in self.markertoinclude:
                self.log.info(f" + {m}")
        if self.marker_array:
            self.log.info(f"Markers excluded from {self.method.capitalize()} clustering:")
            for m in self.marker_array:
                self.log.info(f" - {m}")

    def _prepare_data(self):
        """Subset to markers safely and stage data for optional batch-correction."""
        # make a real copy for raw
        self.adata.raw = self.adata.copy()

        # intersect requested markers with existing var_names
        var_names = pd.Index(self.adata.var_names)
        wanted = pd.Index(self.markertoinclude)
        present = wanted.intersection(var_names)

        missing = wanted.difference(var_names)
        if len(missing) > 0:
            self.log.warning(f"{len(missing)} requested markers not found and will be ignored: {list(missing)[:10]}{' …' if len(missing)>10 else ''}")

        if len(present) == 0:
            raise ValueError("No valid markers found in adata.var_names. Cannot proceed.")

        # mark highly variable = markers to include
        self.adata.var['highly_variable'] = False
        self.adata.var.loc[present, 'highly_variable'] = True

        # subset
        self.adata.raw = self.adata
        self.adata = self.adata[:, self.adata.var['highly_variable']].copy()
        self.adata.layers['raw_value'] = self.adata.X
        sc.pp.pca(self.adata, n_comps=len(self.adata.var.index)-1)
        sc.pp.scale(self.adata, max_value=10)

    def _batch_correction(self):
        """Batch correction using external R cyCombine script (expects tmp.csv; produces corrected_data.csv)."""
        self.log.info("Performing batch correction using cyCombine")
        if self.batch and self.batch_method == 'cyCombine':
            self.adata.layers['imputed'] = sc.pp.combat(self.adata, key=self.batchcov, inplace=False)
        elif self.batch and self.batch_method == 'harmony':
            ho = hm.run_harmony(self.adata.X, self.adata.obs, self.batchcov)
            self.adata.layers['imputed'] = np.array(pd.DataFrame(ho.Z_corr).T)
        self.adata.X = self.adata.layers['imputed']
        sc.pp.pca(self.adata, n_comps=len(self.adata.var.index) - 1)

    def _run_dimensionality_reduction(self):
        method = self.dimensionality_reduction.lower()
        if method == "umap":
            self.log.info("Running UMAP dimensionality reduction.")
            sc.pp.neighbors(self.adata, use_rep="X", transformer="pynndescent")
            try:
                sc.tl.umap(self.adata,min_dist=self.mindist, spread=self.spread,random_state=42)
            except TypeError:
                # densmap not supported in this umap version
                raise ValueError(f"Unsupported dimensionality reduction method: {self.dimensionality_reduction}")
        elif method == "pacmap":
            self.log.info("Running PaCMAP dimensionality reduction.")
            pacmap_reducer = pacmap.PaCMAP(
                n_components=2,
                n_neighbors=15,
                MN_ratio=self.MN_ratio,
                FP_ratio=self.FP_ratio,
                distance='euclidean',
                lr=0.5,
                num_iters=1000,
                verbose=False,
                apply_pca=True,
                intermediate=False,
                random_state=42,
                save_tree=False
            )
            self.adata.obsm['X_umap'] = pacmap_reducer.fit_transform(self._to_dense(self.adata.X))
        else:
            raise ValueError(f"Unsupported dimensionality reduction method: {self.dimensionality_reduction}")

    def _execute_clustering(self):
        m = self.method.lower()
        if m == 'phenograph':
            self._run_phenograph()
        elif m == 'flowsom':
            self._run_flowsom()
        elif m == 'via':
            self._run_via()
        else:
            raise ValueError(f"Unsupported clustering method: {self.method}")

    def _run_phenograph(self):
        self.log.info("Running Phenograph clustering.")
        n_cells = self.adata.n_obs
        k = int(self.k_coef)
        if k <= 1 or k >= n_cells:
            raise ValueError(f"k_coef must be in [2, n_cells-1]. Got k={k}, n_cells={n_cells}.")
        self.communities, self.graph, self.Q = sce.tl.phenograph(
            self._to_dense(self.adata.obsm['X_pca']),
            k=k,
            seed=42,
            clustering_algo="leiden",
            directed=False,
            primary_metric="euclidean",
            q_tol=0.005,
            prune=False,
            min_cluster_size=1,
            n_jobs=int(self.thread)
        )

    def _run_flowsom(self):
        self.log.info("Running FlowSOM clustering.")
        try:
            fsom = fs.FlowSOM(
                self._to_dense(self.adata.X),
                cols_to_use=list(range(self.adata.n_vars)),
                xdim=10, ydim=10,
                n_clusters=int(self.maxclus),
                seed=42
            )
            self.communities = fsom.metacluster_labels
        except Exception as e:
            self.log.error(f"FlowSOM failed: {e}")
            raise

    def _run_via(self):
        self.log.info("Running VIA clustering.")
        print(self.adata)
        try:
            p = via.VIA(
                self._to_dense(self.adata.obsm['X_pca']),
                random_seed=42,
                knn=int(self.knn),
                root_user=self.root_user,
                jac_weighted_edges=False,
                distance='l2',
                small_pop=10,
                resolution_parameter=float(self.resolution),
                num_threads=int(self.thread)
            )
            p.run_VIA()
            self.communities = p.labels
        except Exception as e:
            self.log.error(f"VIA failed: {e}")
            raise

    def _update_results(self):
        """Write clustering + DR back to both adata and backup."""
        if self.runtime in ['Full', 'Clustering']:
            if self.communities is None:
                raise RuntimeError("Clustering did not run or returned no labels.")
            if len(self.communities) != self.adata.n_obs:
                raise ValueError("Length of communities does not match number of observations.")
            cluster_categories = pd.Categorical(self.communities)
            for key in ['pheno_leiden', 'cluster']:
                self.adata.obs[key] = cluster_categories
                self.adataback.obs[key] = cluster_categories

        if self.runtime in ['Full', 'UMAP']:
            if 'X_umap' in self.adata.obsm:
                self.adataback.obsm['X_umap'] = self.adata.obsm['X_umap']

    def subset_adata_by_cluster(self, cluster_key="pheno_leiden", fraction=0.1, random_state=42):
        """
        Subset to a fraction of cells per-cluster (reproducible).
        """
        if cluster_key not in self.adata.obs.columns:
            raise KeyError(f"'{cluster_key}' not found in adata.obs. Run clustering first.")
        rng = np.random.default_rng(random_state)
        selected_indices = []
        for cl in self.adata.obs[cluster_key].unique():
            idx = self.adata.obs.index[self.adata.obs[cluster_key] == cl]
            n = max(1, int(len(idx) * float(fraction)))
            chosen = rng.choice(idx, size=n, replace=False)
            selected_indices.extend(chosen)
        self.new_adata = self.adata[selected_indices].copy()
        return self.new_adata

    def run_shap_explainability(self, cell_idx=None):
        """
        Train a RF on (subsampled) data and compute SHAP values per cluster.
        Saves one PDF per class in <output_folder>/Explainability/.
        """
        self.log.info("Running SHAP explainability for clustering results.")
        self._folder = os.path.join(self.output_folder, "Explainability")
        self._createdir(self._folder)

        # ensure we have a subsample
        if self.new_adata is None:
            self.log.info("No subsample found; sampling 10% per cluster by default.")
            self.subset_adata_by_cluster(cluster_key="pheno_leiden", fraction=0.1, random_state=42)

        try:
            X = self._to_dense(self.new_adata.X)
            y = self.new_adata.obs['pheno_leiden'].cat.codes  # numeric classes
            feature_names = list(self.new_adata.var_names.astype(str))

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )

            self.log.info("Training RandomForest classifier for SHAP.")
            model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=self.thread)
            model.fit(X_train, y_train)

        except Exception:
            traceback.print_exc()
            self.log.error("Error during model training.")
            raise

        # build explainer
        try:
            self.log.info("Creating fasttreeshap explainer and computing SHAP values.")
            try:
                explainer = fasttreeshap.TreeExplainer(model, algorithm='auto', n_jobs=self.thread)
                shap_values = explainer.shap_values(X_test)
            except Exception:
                self.log.warning("fasttreeshap failed; falling back to shap.TreeExplainer.")
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
        except Exception:
            traceback.print_exc()
            self.log.error("Error during SHAP computation.")
            raise

        # plotting per class
        try:
            num_clusters = len(np.unique(y))
            husl_palette = sns.color_palette("husl", num_clusters)
            cmap = ListedColormap(husl_palette)  # available if you want to pass to other plots

            # Align classes to model.classes_ order
            classes = list(model.classes_)  # numeric class codes
            self.log.info(f"Saving SHAP summary plots for {len(classes)} classes.")
            # shap_values is:
            #  - list of arrays [n_classes], each (n_samples, n_features) for multiclass
            #  - or array (n_samples, n_features) for binary/regression
            if isinstance(shap_values, list):
                for i, cls in enumerate(classes):
                    cluster_label = f"Cluster_{cls}"
                    shap.summary_plot(
                        shap_values[i], X_test,
                        feature_names=feature_names, show=False
                    )
                    plt.gcf().set_facecolor('white')
                    plt.gca().grid(False)
                    plt.title(cluster_label)
                    plt.savefig(os.path.join(self._folder, f"shap_summary_{cluster_label}.pdf"),
                                format='pdf', facecolor='white', bbox_inches='tight')
                    plt.close()
            else:
                # binary case returns array; save one plot
                plt_title = "SHAP_summary_binary"
                shap.summary_plot(
                    shap_values, X_test,
                    feature_names=feature_names, show=False
                )
                plt.gcf().set_facecolor('white')
                plt.gca().grid(False)
                plt.title(plt_title)
                plt.savefig(os.path.join(self._folder, f"{plt_title}.pdf"),
                            format='pdf', facecolor='white', bbox_inches='tight')
                plt.close()

            self.log.info("SHAP explainability completed and plots saved.")

        except Exception:
            traceback.print_exc()
            self.log.error("Error during SHAP plotting or saving.")
            raise

    # ---------- utilities ----------

    @staticmethod
    def _to_dense(X):
        return X.toarray() if sparse.issparse(X) else X
