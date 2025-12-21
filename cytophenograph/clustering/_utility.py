"""Utility mixin for clustering workflows."""
import os
import numpy as np
import pandas as pd
import scanpy as sc
import pacmap
import harmonypy as hm
import sys
from scipy import sparse


class ClusteringUtilityMixin:
    """Shared helper methods for :class:`~cytophenograph.clustering.Clustering`."""

    def _createdir(self, directory):
        """Create ``directory`` (and parents) if it does not yet exist."""
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

    def _log_markers(self):
        """Emit logging statements summarising included and excluded markers."""
        if self.markertoinclude:
            self.log.info(f"Markers used for {self.method.capitalize()} clustering:")
            for marker in self.markertoinclude:
                self.log.info(f" + {marker}")
        if self.marker_array:
            self.log.info(f"Markers excluded from {self.method.capitalize()} clustering:")
            for marker in self.marker_array:
                self.log.info(f" - {marker}")

    def _prepare_data(self):
        """Subset to markers safely and stage data for optional batch-correction."""
        self.adata.raw = self.adata.copy()

        var_names = pd.Index(self.adata.var_names)
        wanted = pd.Index(self.markertoinclude)
        present = wanted.intersection(var_names)
        missing = wanted.difference(var_names)
        if len(missing) > 0:
            sample = list(missing)[:10]
            ellipsis = " …" if len(missing) > 10 else ""
            self.log.warning(
                f"{len(missing)} requested markers not found and will be ignored: {sample}{ellipsis}"
            )

        if len(present) == 0:
            self.log.error("No valid markers found in adata.var_names. Cannot proceed.")

        self.adata.var['highly_variable'] = False
        self.adata.var.loc[present, 'highly_variable'] = True

        self.adata.raw = self.adata
        self.adata = self.adata[:, self.adata.var['highly_variable']].copy()
        self.adata.layers['raw_value'] = self.adata.X
        sc.pp.pca(self.adata, n_comps=len(self.adata.var.index) - 1)
        sc.pp.scale(self.adata, max_value=10)

    def _batch_correction(self):
        """Batch correction using cyCombine or harmony."""
        self.log.info("Performing batch correction.")
        if self.batch and self.batch_method == 'cyCombine':
            self.adata.layers['imputed'] = sc.pp.combat(self.adata, key=self.batchcov, inplace=False)
        elif self.batch and self.batch_method == 'harmony':
            ho = hm.run_harmony(self.adata.X, self.adata.obs, self.batchcov)
            self.adata.layers['imputed'] = np.array(pd.DataFrame(ho.Z_corr).T)
        self.adata.X = self.adata.layers['imputed']
        sc.pp.pca(self.adata, n_comps=len(self.adata.var.index) - 1)

    def _run_dimensionality_reduction(self):
        """Compute the configured dimensionality-reduction embedding for ``adata``."""
        method = self.dimensionality_reduction.lower()
        if method == "umap":
            self.log.info("Running UMAP dimensionality reduction.")
            sc.pp.neighbors(self.adata, use_rep="X", transformer="pynndescent")
            try:
                sc.tl.umap(self.adata,
                           min_dist=self.mindist,
                           spread=self.spread,
                           random_state=42)
                self.adata.obsm['X_UMAP'] = self.adata.obsm['X_umap']
            except (ValueError, Exception) as e:
                self.log.error(
                    f"Dimensionality reduction method: {self.dimensionality_reduction} fail."
                )
                sys.exit(1)
        elif method == "pacmap":
            self.log.info("Running PaCMAP dimensionality reduction.")
            try:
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
                self.adata.obsm['X_PaCMAP'] = pacmap_reducer.fit_transform(self._to_dense(self.adata.X))
            except (ValueError, Exception) as e:
                self.log.error(
                    f"Dimensionality reduction method: {self.dimensionality_reduction} fail."
                )
                sys.exit(1)
        else:
            self.log.error(f"Unsupported dimensionality reduction method: {self.dimensionality_reduction}")

    def _update_results(self):
        """Write clustering + DR back to both adata and backup."""
        if self.runtime in ['Full', 'Clustering']:
            if self.communities is None:
                self.log.error("Clustering did not run or returned no labels.")
            if len(self.communities) != self.adata.n_obs:
                self.log.error("Length of communities does not match number of observations.")
            cluster_categories = pd.Categorical(self.communities)
            for key in ['pheno_leiden', 'cluster']:
                self.adata.obs[key] = cluster_categories
                self.adataback.obs[key] = cluster_categories

        if self.runtime in ['Full', 'UMAP']:
            if 'X_umap' in self.adata.obsm:
                self.adataback.obsm['X_umap'] = self.adata.obsm['X_umap']

    @staticmethod
    def _to_dense(X):
        """Return a dense NumPy array regardless of whether ``X`` is sparse."""
        return X.toarray() if sparse.issparse(X) else X
