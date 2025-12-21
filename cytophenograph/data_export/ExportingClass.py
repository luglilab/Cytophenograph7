import os
import shutil
import scipy.sparse
from sklearn.preprocessing import MinMaxScaler
import scanpy as sc
import warnings
from cytophenograph.utility.LogClass import LoggerSetup
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

class Exporting:
    def __init__(self, adata, output_folder, analysis_name, runtime, tool, k_coef=None, knn=None):
        """
        Initialize the exporting workflow with metadata about the current run.

        Parameters:
        - adata: AnnData, the annotated data matrix to export.
        - output_folder: str, the destination directory for exported artifacts.
        - analysis_name: str, the name used to prefix generated files.
        - runtime: str, the pipeline mode that determines export breadth.
        - tool: str, the clustering tool identifier (e.g., Phenograph, VIA, FlowSOM).
        - k_coef: Optional[int], the Phenograph neighborhood size when applicable.
        - knn: Optional[int], the VIA nearest-neighbor count when applicable.

        Returns:
        - None
        """
        self.adata = adata
        self.output_folder = output_folder
        self.analysis_name = analysis_name
        self.runtime = runtime
        self.tool = tool
        self.k_coef = k_coef
        self.knn = knn
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        # Set up logging
        self.log = LoggerSetup.setup_logging()
        sc.settings.verbosity = 0

    sc.settings.verbosity = 0
    warnings.filterwarnings("ignore", category=FutureWarning)

    def exporting(self):
        """
        Orchestrate the full exporting routine based on runtime and clustering tool.

        Returns:
        - None
        """
        if self.log:
            self.log.warning("PART 4")
            self.log.info("Output Generation")

        # Attempt to remove 'remove_from_FM' column if it exists
        try:
            del self.adata.obs['remove_from_FM']
        except KeyError:
            pass

        if self.runtime != 'UMAP':
            self._handle_non_umap_runtime()
        else:
            self._handle_umap_runtime()

        self._cleanup_files()

        # NEW: collect all .svg files into SVG/ subfolder
        self._collect_svg_files()

        if self.log:
            self.log.warning("PART 5")
            self.log.info("End")

    def _handle_non_umap_runtime(self):
        """
        Route exporting logic when full clustering outputs are required.
        Returns:
        - None
        """
        if self.tool == "Phenograph":
            self._export_phenograph()
        elif self.tool == "VIA":
            self._export_via()
        else:
            self._export_flowsom()

    def _export_phenograph(self):
        """
        Prepare and export results generated with Phenograph clustering.

        Returns:
        - None
        """
        cluster_col = f"{self.tool}_{self.k_coef}"
        self.adata.obs[cluster_col] = self.adata.obs['cluster'].astype("str")
        del self.adata.obs['cluster']
        del self.adata.obs[cluster_col]
        self.adata.obs.rename(columns={"pheno_leiden": "Phenograph_cluster"}, inplace=True)
        self._scale_data()
        self._write_h5ad()
        self._remove_intermediate_files()

    def _export_via(self):
        """
        Prepare and export results generated with VIA clustering.

        Returns:
        - None
        """
        cluster_col = f"{self.tool}_{self.knn}"
        self.adata.obs[cluster_col] = self.adata.obs['cluster'].astype("str")
        del self.adata.obs['cluster']
        del self.adata.obs[cluster_col]
        cluster_tool_col = f"{self.tool}_cluster"
        # self.adata.obs[cluster_tool_col] = self.adata.obs[cluster_tool_col].astype('category')
        self._scale_data()
        self._write_h5ad()
        self._remove_intermediate_files()

    def _export_flowsom(self):
        """
        Prepare and export results generated with FlowSOM clustering.

        Returns:
        - None
        """
        del self.adata.obs['cluster']
        self._scale_data()
        self._write_h5ad()
        self._remove_intermediate_files()

    def _handle_umap_runtime(self):
        """
        Route exporting logic for dimensionality-reduction-only runs.

        Returns:
        - None
        """
        self.adata.layers['scaled01'] = self.scaler.fit_transform(self.adata.X)
        self.adata.X = self.adata.layers['scaled01']
        self.adata.layers['scaled01'] = scipy.sparse.csr_matrix(self.adata.layers['scaled01'])
        self._write_h5ad()
        self._remove_intermediate_files()

    def _scale_data(self):
        """
        Apply min-max scaling and store the transformed data in AnnData layers.

        Returns:
        - None
        """
        self.adata.layers['scaled01'] = self.scaler.fit_transform(self.adata.layers['raw_value'])
        self.adata.X = self.adata.layers['scaled01']
        self.adata.layers['scaled01'] = scipy.sparse.csr_matrix(self.adata.layers['scaled01'])

    def _write_h5ad(self):
        """
        Persist the AnnData object to an `.h5ad` file on disk.

        Returns:
        - None
        """
        if self.tool == "FlowSOM":
            for attr in ['distance_to_bmu', 'metaclustering']:
                if attr in self.adata.obs:
                    del self.adata.obs[attr]
        output_path = "/".join([self.output_folder, f"{self.analysis_name}.h5ad"])
        self.adata.write(output_path)

    def _remove_intermediate_files(self):
        """
        Delete known temporary CSV files created during exporting.

        Returns:
        - None
        """
        try:
            os.remove(os.path.join(self.output_folder, "tmp.csv"))
            os.remove(os.path.join(self.output_folder, "corrected_data.csv"))
        except FileNotFoundError:
            pass

    def _remove_tmp_file(self):
        """
        Remove `tmp.csv` from the output directory when present.

        Returns:
        - None
        """
        tmp_file_path = os.path.join(self.output_folder, "tmp.csv")
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)
        else:
            pass

    def _cleanup_files(self):
        """
        Finalize exporting by removing temporary and concatenated output files.

        Returns:
        - None
        """
        # Check and remove tmp.csv if it exists
        self._remove_tmp_file()

        try:
            os.remove(
                os.path.join(self.output_folder, f"{self.analysis_name}_ConcatenatedCells_concatenate_after_QC.fcs"))
            os.remove(os.path.join(self.output_folder, f"{self.analysis_name}_ConcatenatedCells.fcs"))
        except FileNotFoundError:
            pass

    def _collect_svg_files(self):
        """
        Scan the output folder for .svg files and copy them into
        a 'SVG' subdirectory under output_folder.

        Returns:
        - None
        """
        if self.runtime != "UMAP":
            svg_folder = os.path.join(self.output_folder, "SVG")
            os.makedirs(svg_folder, exist_ok=True)

            for root, dirs, files in os.walk(self.output_folder):
                for fname in files:
                    if fname.lower().endswith(".svg"):
                        src = os.path.join(root, fname)
                        dst = os.path.join(svg_folder, fname)
                        try:
                            shutil.move(src, dst)
                        except OSError:
                            pass
