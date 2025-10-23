"""Core DataImporter class definition."""

import warnings

import pandas as pd
import scanpy as sc

from ..utility.LogClass import LoggerSetup
from .io import IOMixin
from .markers import MarkerMixin
from .processing import ProcessingMixin

warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)


class DataImporter(MarkerMixin, ProcessingMixin, IOMixin):
    """Import and prepare cytometry data for downstream analyses."""

    def __init__(
        self,
        input_folder,
        info_file,
        marker_list,
        filetype,
        cellnumber,
        downsampling,
        remove_outliers=False,
        outlier_threshold=3.0,
        scaling=False,
        arcsin_cofactor=5,
        group_features=None,
    ):
        if group_features is None:
            group_features = []

        self.input_folder = input_folder
        self.info_file = info_file
        self.marker_list = marker_list
        self.filetype = filetype
        self.cellnumber = cellnumber
        self.downsampling = downsampling
        self.remove_outliers = remove_outliers
        self.outlier_threshold = outlier_threshold
        self.anndata_list = []
        self.cleaning = {}
        self.scaling = scaling
        self.log = LoggerSetup.setup_logging()
        self.arcsin_cofactor = arcsin_cofactor
        self.group_features = group_features
        sc.settings.verbosity = 0

    def read_info_file(self):
        """Read the info file and return it as a DataFrame."""
        df_info = pd.read_excel(self.info_file, header=0)
        return df_info.fillna("0")
