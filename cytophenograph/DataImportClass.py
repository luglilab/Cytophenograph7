import os
import sys
import glob
import pandas as pd
import anndata
import scanpy as sc
import fcsy
import numpy as np
from scipy.stats import zscore
import warnings
from fcsy import DataFrame
from .LogClass import LoggerSetup   # ← make it relative (dot)
import scprep
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)



class DataImporter:
    """
    A class responsible for importing and preparing data for analysis.
    """

    def __init__(self, input_folder, info_file, marker_list, filetype, cellnumber, downsampling, remove_outliers=False,
                 outlier_threshold=3.0, scaling=False,
                 arcsin_cofactor=5, group_features=[]):
        """
        Initialize the DataImporter class with the given parameters.

        :param input_folder: Path to the folder containing input files.
        :param info_file: Path to the info file.
        :param marker_list: Path to the marker list file.
        :param filetype: Type of input files (CSV or FCS).
        :param cellnumber: Number of cells for downsampling.
        :param downsampling: Downsampling method (All, Balanced, Fixed).
        :param remove_outliers: Flag to control outlier removal.
        :param outlier_threshold: Threshold for outlier detection.
        :param arcsin_cofactor
        :param group_features
        """
        self.input_folder = input_folder
        self.info_file = info_file
        self.marker_list = marker_list
        self.filetype = filetype
        self.cellnumber = cellnumber
        self.downsampling = downsampling
        self.remove_outliers = remove_outliers
        self.outlier_threshold = outlier_threshold
        self.anndata_list = []  # List to hold AnnData objects for each file
        self.cleaning = {}  # Dictionary to hold cleaning statistics
        self.scaling = scaling
        # Set up logging
        self.log = LoggerSetup.setup_logging()
        self.arcsin_cofactor = arcsin_cofactor
        self.group_features = group_features
        sc.settings.verbosity = 0

    def read_info_file(self):
        """
        Read the info file and return it as a pandas DataFrame.
        Missing values (NaN) will be replaced with 0.

        :return: DataFrame containing the info file data.
        """
        df_info = pd.read_excel(self.info_file, header=0)
        df_info = df_info.fillna("0")
        return df_info

    def import_all_event(self):
        """
        Scan the input folder and return a list of all CSV or FCS file paths.

        :return: List of file paths.
        """
        os.chdir(self.input_folder)

        if self.filetype == "CSV":
            all_files = glob.glob(os.path.join(self.input_folder, "*.csv"))
        else:
            all_files = glob.glob(os.path.join(self.input_folder, "*.fcs"))

        return all_files

    def concatenate_dataframe(self, info_file, csv_list):
        """
        Concatenate dataframes from the list of CSV/FCS files and return an AnnData object.

        :param info_file: DataFrame containing the info file data.
        :param csv_list: List of CSV/FCS file paths.
        :return: Concatenated AnnData object and markers order.
        """
        self.log.warning("PART 1")
        self.log.info("Files concatenation")
        pandas_df_list = []

        for file_path in csv_list:
            if self.filetype == "CSV":
                pandas_df_list.append(self.create_df(file_path))
            else:
                pandas_df_list.append(self.read_fcs(file_path))

        if all([len(pandas_df_list[0].columns.intersection(df.columns)) == pandas_df_list[0].shape[1]
                for df in pandas_df_list]):
            try:
                for df in pandas_df_list:
                    if df.isnull().values.any():
                        self.log.error("Error: DataFrame contains NaN values.")
                        sys.exit(1)

                    if df.columns.duplicated().any():
                        self.log.error("Error: DataFrame contains duplicate column headers.")
                        sys.exit(1)

                    if not np.issubdtype(df.to_numpy().dtype, np.number):
                        self.log.error("Error: DataFrame contains non-numeric values.")
                        sys.exit(1)

                    sample_name = df.index[0].rsplit('_', 1)[0]

                    if sample_name in info_file["Sample"].tolist():
                        ann_tmp = anndata.AnnData(df)
                        ann_tmp.obs['Sample'] = sample_name
                        ann_tmp.obs['Cell_type'] = self._get_obs_value(info_file, 'Cell_type', sample_name)
                        ann_tmp.obs['EXP'] = self._get_obs_value(info_file, 'EXP', sample_name)
                        ann_tmp.obs['ID'] = self._get_obs_value(info_file, 'ID', sample_name)
                        ann_tmp.obs['Time_point'] = self._get_obs_value(info_file, 'Time_point', sample_name)
                        ann_tmp.obs['Condition'] = self._get_obs_value(info_file, 'Condition', sample_name)
                        ann_tmp.obs['Count'] = self._get_obs_value(info_file, 'Count', sample_name)

                        self.anndata_list.append(ann_tmp)
                    else:
                        self.log.error(f"Error, the file {sample_name} is not in the Sample column of the Info File.")
                        sys.exit(1)

                if len(self.anndata_list) == 1:
                    self.adata = self.anndata_list[0]
                else:
                    self.adata = self.anndata_list[0].concatenate(self.anndata_list[1:], index_unique=None)

                self.adata.layers['raw_value'] = self.adata.X
                self.adata.var_names = [name.split(":: ")[-1] for name in self.adata.var_names]

                if self.scaling:
                    self.apply_scaling()

            except (ValueError, Exception) as e:
                self.log.error(f"Error. Please check the Info File Header or Data Files Header. Details: {e}")
                sys.exit(1)
        else:
            self.log.error(
                "Error. Columns mismatch between data files. Please check the Info File Header or Data Files Header.")
            sys.exit(1)

        if self.remove_outliers:
            self.log.info("Outlier removal is enabled. Performing outlier detection and removal.")
            self.adata = self.remove_outliers_method(self.adata, threshold=self.outlier_threshold)

        self.cleaning.update({"After Outlier Removal": self.adata.shape[0]})

        if self.downsampling == "Fixed" and self.cellnumber < self.adata.shape[0]:
            sc.pp.subsample(self.adata, n_obs=self.cellnumber, random_state=42)

        self.cleaning.update({"Before QC": self.adata.shape[0]})
        self.log.info(f"{self.adata.shape[0]} cells undergo clustering analysis")

        self.adata.raw = self.adata
        return self.adata

    def apply_scaling(self):
        """
        Apply arcsinh scaling on intensity values in adata and save in self.adata.X.
        """
        self.log.info("Applying arcsinh scaling on intensity values.")
        self.adata.raw = self.adata
        self.adata.X = scprep.transform.arcsinh(self.adata.X , cofactor=int(self.arcsin_cofactor))

    def remove_outliers_method(self, adata, threshold=3.0, method='zscore'):
        """
        Detect and remove outliers from intensity values in adata.

        :param adata: AnnData object with biexponentially transformed intensity values.
        :param threshold: Threshold for outlier detection, default 3 for z-score.
        :param method: Method for outlier detection ('zscore' or 'iqr').

        :return: AnnData object with outliers removed.
        """
        if method == 'zscore':
            z_scores = np.abs(zscore(adata.X, axis=0))
            mask = (z_scores < threshold).all(axis=1)
        elif method == 'iqr':
            Q1 = np.percentile(adata.X, 25, axis=0)
            Q3 = np.percentile(adata.X, 75, axis=0)
            IQR = Q3 - Q1
            mask = ((adata.X >= (Q1 - 1.5 * IQR)) & (adata.X <= (Q3 + 1.5 * IQR))).all(axis=1)
        else:
            raise ValueError("Method should be 'zscore' or 'iqr'.")

        return adata[mask, :]

    def loadmarkers(self):
        """
        Read the marker list file and return the file path and name.

        :return: Tuple containing the file path and file name.
        """
        if os.path.exists(self.marker_list):
            return os.path.split(self.marker_list)
        else:
            self.log.error("Marker list file does not exist.")
            sys.exit(1)

    def checkmarkers(self):
        """
        Check if the markers in the file are present in the concatenated data.

        :return: List of markers.
        """
        # Read marker list from file
        self.marker_array = [line.rstrip() for line in open(self.marker_list)]
        self.marker_array = [marker.split(":: ")[-1] for marker in self.marker_array]

        # Verify each marker's presence in the AnnData var_names
        for marker in self.marker_array:
            if marker not in self.adata.var_names:
                self.log.error(f"Marker {marker} not found in Matrix.")
                sys.exit(1)

        return self.marker_array

    def splitmarker(self):
        """
        Split markers into included and excluded lists.

        :return: List of markers to include in the analysis.
        """
        # Create a list of markers to include, excluding those in the marker array
        self.marker = self.adata.var_names.to_list()
        self.markertoinclude = [i for i in self.marker if i not in self.marker_array]
        return self.markertoinclude

    def _get_obs_value(self, info_file, column, sample_name):
        value = info_file[column].loc[info_file['Sample'] == sample_name]
        return ''.join(e for e in value.to_string().split()[-1] if e.isalnum())

    def create_df(self, path_csv_file):
        df = pd.read_csv(path_csv_file, header=0)

        if self.downsampling == "Balanced" and self.cellnumber < df.shape[0]:
            df = df.sample(n=int(self.cellnumber), random_state=42, ignore_index=True)

        df.index = self._generate_barcode(df, path_csv_file)
        return df

    def read_fcs(self, path_fcs_file):
        df = DataFrame.from_fcs(path_fcs_file,
                                channel_type='multi')

        df.columns = df.columns.map(' :: '.join)
        df.columns = df.columns.str.replace('[\",\']', '')
        df.columns = df.columns.str.rstrip(': ')

        if self.downsampling == "Balanced" and self.cellnumber < df.shape[0]:
            df = df.sample(n=int(self.cellnumber), random_state=42, ignore_index=True)

        df.index = self._generate_barcode(df, path_fcs_file)
        return df

    def _generate_barcode(self, df, file_path):
        base_name = os.path.basename(file_path).split(".")[0]
        return [f"{base_name}_{i}" for i in range(1, df.shape[0] + 1)]

    def generate_combination_obs(self):
        """
        Generate new observation columns in obs for all possible combinations of elements in `self.group_features`,
        using 2 or 3 features, and add them to the list of original columns.
        Always include the base columns (`Cell_type`, `EXP`, `ID`, `Time_point`, `Condition`, `Count`) if they
        have more than one unique value.

        Returns a list containing the original columns and valid new combination column names.
        """
        from itertools import combinations

        # Define the base columns to always include if they have more than one unique value
        base_columns = ['Cell_type', 'EXP', 'ID', 'Time_point', 'Condition', 'Count']

        # Check if each base column exists in adata.obs and has more than one unique value
        valid_base_columns = [col for col in base_columns if
                              col in self.adata.obs.columns and self.adata.obs[col].nunique() > 1]

        # If no valid base columns remain, return an empty list
        if not valid_base_columns:
            self.log.error("No valid base columns with more than one unique value.")
            return []

        # Initialize the list with the validated base columns
        col_list = valid_base_columns.copy()

        # Generate combinations of 2 and 3 elements from the valid base columns
        for r in [2, 3]:  # r=2 for two-feature combinations, r=3 for three-feature combinations
            for combo in combinations(valid_base_columns, r):
                # Generate a new column name based on the combination
                new_col_name = "_".join(combo)

                # Concatenate the values for each combination into a new column in obs
                self.adata.obs[new_col_name] = self.adata.obs[combo[0]].astype(str)
                for col in combo[1:]:
                    self.adata.obs[new_col_name] += "_" + self.adata.obs[col].astype(str)

                # Append the new combination column to col_list
                col_list.append(new_col_name)

                # Debug print for each generated combination
                self.log.info("Generated combination:", new_col_name)

        return col_list
