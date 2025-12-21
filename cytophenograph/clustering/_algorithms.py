"""Clustering algorithm mixins."""
import scanpy.external as sce
import flowsom as fs
import pyVIA.core as via
import numpy as np
import pandas as pd


class ClusteringAlgorithmsMixin:
    """Specialised clustering algorithm runners."""

    def _run_phenograph(self):
        """Execute the Phenograph algorithm and populate ``self.communities``."""
        self.log.info("Running Phenograph clustering.")
        n_cells = self.adata.n_obs
        k = int(self.k_coef)
        if k <= 1 or k >= n_cells:
            self.log.error(f"k_coef must be in [2, n_cells-1]. Got k={k}, n_cells={n_cells}.")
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
        """Run FlowSOM on the current data matrix and store cluster labels."""
        self.log.info("Running FlowSOM clustering.")
        try:
            fsom = fs.FlowSOM(
                self._to_dense(self.adata.X),
                cols_to_use=list(range(self.adata.n_vars)),
                xdim=10, ydim=10,
                n_clusters=int(self.maxclus),
                seed=42
            )

            labels = np.asarray(fsom.metacluster_labels)

            counts = pd.Series(labels).value_counts()  # biggest -> smallest
            order = counts.index.to_list()
            remap = {old: new for new, old in enumerate(order)}

            self.communities = np.vectorize(remap.get)(labels).astype(int)

            self._flowsom_label_map = remap
            self._flowsom_cluster_sizes = counts.to_dict()

        except Exception as exc:
            self.log.error(f"FlowSOM failed: {exc}")
            raise

    def _run_via(self):
        """Apply the VIA algorithm and capture resulting cluster assignments."""
        self.log.info("Running VIA clustering.")
        try:
            process = via.VIA(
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
            process.run_VIA()
            self.communities = process.labels
        except Exception as exc:
            self.log.error(f"VIA failed: {exc}")
            raise
