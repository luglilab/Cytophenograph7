import warnings
import random
import numpy as np
import scanpy as sc

from ..utility.LogClass import LoggerSetup
from ._utility import ClusteringUtilityMixin
from ._algorithms import ClusteringAlgorithmsMixin
from ._explainability import ClusteringExplainabilityMixin

warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

random.seed(42)
np.random.seed(42)


class Clustering(ClusteringUtilityMixin, ClusteringAlgorithmsMixin, ClusteringExplainabilityMixin):
    """A class responsible for performing clustering on single-cell/flow data."""

    sc.settings.verbosity = 0

    def __init__(
        self, adata, output_folder, method, k_coef, knn, resolution, maxclus, thread,
        runtime, batchcov, batch, root_user, fnull, path_cycombine, batch_method,
        markertoinclude, marker_array, dimensionality_reduction="UMAP",
        MN_ratio=0.5, FP_ratio=2.0, spread=1.0, mindist=0.5
    ):
        """Initialise a clustering run with configuration, datasets and parameters."""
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

        self.adataback = None
        self.communities = None
        self.new_adata = None

        self._createdir(self.output_folder)

    def runclustering(self):
        """Run the full pipeline (prep -> (optional batch) -> scale -> DR -> clustering -> update results)."""
        self.log.warning("PART 2")
        self.log.info(f"Using {self.method.capitalize()} for clustering.")
        self._log_markers()
        self.adataback = self.adata.copy()
        self._prepare_data()
        if self.batchbool:
            self._batch_correction()
        if self.runtime in ['Full', 'UMAP']:
            self.log.info("Performing dimensionality reduction…")
            self._run_dimensionality_reduction()
        if self.runtime in ['Full', 'Clustering']:
            self.log.info("Running clustering algorithm…")
            self._execute_clustering()
        self._update_results()
        self.log.info("Clustering analysis complete.")
        return self.adata

    def _execute_clustering(self):
        """Dispatch to the selected clustering backend based on ``self.method``."""
        method_name = self.method.lower()
        if method_name == 'phenograph':
            self._run_phenograph()
        elif method_name == 'flowsom':
            self._run_flowsom()
        elif method_name == 'via':
            self._run_via()
        else:
            raise ValueError(f"Unsupported clustering method: {self.method}")
