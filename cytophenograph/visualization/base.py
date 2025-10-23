import os, re, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from ..utility.LogClass import LoggerSetup
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

class VisualizationBase:
    """
    Holds shared state (__init__), helpers, and the orchestration (runvisualization).
    Concrete plotting lives in mixins.
    """
    def __init__(self, adata, output_folder, tool, runtime, analysis_name, feattoplot, dimensionality_reduction):
        self.adata = adata
        self.output_folder = output_folder
        self.tool = tool
        self.dpi = 300
        self.runtime = runtime
        self.analysis_name = analysis_name
        self.feattoplot = feattoplot
        self.log = LoggerSetup.setup_logging()
        self.dimensionality_reduction = dimensionality_reduction

        sc.settings.autoshow = False
        sc.settings.set_figure_params(dpi=300, facecolor="white", dpi_save=330, figsize=(10, 10))

    # ---------- Orchestrator ----------
    def runvisualization(self):
        self.log.warning("PART 3")

        # (1) Generate/concatenate + DR (UMAP/PACMAP)
        self.generation_concatenate()
        if self.runtime in ["Full", "UMAP"]:
            if self.dimensionality_reduction == "UMAP":
                self.plot_umap()
            else:
                self.plot_pacmap()

        # (2) Clustering visualizations
        if self.runtime in ["Full", "Clustering"]:
            self.matrixplot()
            self.plot_frequency_combined()

        # (3) General visualizations
        self.boxplots_proportions_over_obs()
        self.plot_dotplot()

        if self.runtime in ["Full", "UMAP"]:
            if self.dimensionality_reduction == "PACMAP":
                self.remove_string_from_pdf_names()

    # ---------- Shared helpers ----------
    def createdir(self, directory):
        if not os.path.exists(directory):
            os.makedirs(directory)

    def subsample_adata_plotting(self, n=5000, seed=42):
        np.random.seed(seed)
        idx = np.random.choice(self.adata.obs.index, size=min(n, len(self.adata.obs.index)), replace=False)
        self.adata_downsampled = self.adata[idx].copy()

    def _natural_sort_labels(self, labels):
        labels = [str(x) for x in labels]
        nums = pd.to_numeric(labels, errors="coerce")
        if np.isfinite(nums).all():
            return [x for _, x in sorted(zip(nums, labels), key=lambda t: t[0])]
        def keyfunc(s):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]
        return sorted(labels, key=keyfunc)

    def scale_data(self):
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))
        self.adata.layers["scaled01"] = scaler.fit_transform(self.adata.X)