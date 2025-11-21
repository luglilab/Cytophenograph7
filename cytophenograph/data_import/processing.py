"""Data processing helpers for the importer."""

import sys
from itertools import combinations

import anndata
import numpy as np
import scanpy as sc
import scprep
from scipy.stats import zscore


class ProcessingMixin:
    """Provide methods for combining, scaling, and filtering data."""
    def concatenate_dataframe(self, info_file, csv_list):
        """Concatenate a list of CSV/FCS files into a single AnnData object."""

        self.log.warning("PART 1")
        self.log.info("Files concatenation")
        pandas_df_list = []

        for file_path in csv_list:
            if self.filetype == "CSV":
                pandas_df_list.append(self.create_df(file_path))
            else:
                pandas_df_list.append(self.read_fcs(file_path))

        if all(
                [
                    len(pandas_df_list[0].columns.intersection(df.columns))
                    == pandas_df_list[0].shape[1]
                    for df in pandas_df_list
                ]
        ):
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

                    sample_name = df.index[0].rsplit("_", 1)[0]

                    if sample_name in info_file["Sample"].tolist():
                        ann_tmp = anndata.AnnData(df)
                        ann_tmp.obs["Sample"] = sample_name
                        ann_tmp.obs["Cell_type"] = self._get_obs_value(
                            info_file, "Cell_type", sample_name
                        )
                        ann_tmp.obs["EXP"] = self._get_obs_value(
                            info_file, "EXP", sample_name
                        )
                        ann_tmp.obs["ID"] = self._get_obs_value(
                            info_file, "ID", sample_name
                        )
                        ann_tmp.obs["Time_point"] = self._get_obs_value(
                            info_file, "Time_point", sample_name
                        )
                        ann_tmp.obs["Condition"] = self._get_obs_value(
                            info_file, "Condition", sample_name
                        )
                        ann_tmp.obs["Count"] = self._get_obs_value(
                            info_file, "Count", sample_name
                        )

                        self.anndata_list.append(ann_tmp)
                    else:
                        self.log.error(
                            f"Error, the file {sample_name} is not in the Sample column of the Info File."
                        )
                        sys.exit(1)

                if len(self.anndata_list) == 1:
                    self.adata = self.anndata_list[0]
                else:
                    self.adata = self.anndata_list[0].concatenate(
                        self.anndata_list[1:], index_unique=None
                    )

                # >>> REMOVE 'batch' FROM obs IF PRESENT <<<
                if "batch" in self.adata.obs.columns:
                    # self.log.info("Column 'batch' found in .obs; removing it.")
                    self.adata.obs = self.adata.obs.drop(columns=["batch"])

                self.adata.layers["raw_value"] = self.adata.X
                self.adata.var_names = [
                    name.split(":: ")[-1] for name in self.adata.var_names
                ]

                if self.scaling:
                    self.apply_scaling()

            except (ValueError, Exception) as e:
                self.log.error(
                    f"Error. Please check the Info File Header or Data Files Header. Details: {e}"
                )
                sys.exit(1)
        else:
            self.log.error(
                "Error. Columns mismatch between data files. Please check the Info File Header or Data Files Header."
            )
            sys.exit(1)

        if self.remove_outliers:
            self.log.info(
                "Outlier removal is enabled. Performing outlier detection and removal."
            )
            self.adata = self.remove_outliers_method(
                self.adata, threshold=self.outlier_threshold
            )

        self.cleaning.update({"After Outlier Removal": self.adata.shape[0]})

        if self.downsampling == "Fixed" and self.cellnumber < self.adata.shape[0]:
            sc.pp.subsample(self.adata, n_obs=self.cellnumber, random_state=42)

        self.cleaning.update({"Before QC": self.adata.shape[0]})
        self.log.info(f"{self.adata.shape[0]} cells undergo clustering analysis")

        self.adata.raw = self.adata
        return self.adata

    def apply_scaling(self):
        """Apply arcsinh scaling on intensity values."""
        self.log.info("Applying arcsinh scaling on intensity values.")
        self.adata.raw = self.adata
        self.adata.X = scprep.transform.arcsinh(
            self.adata.X, cofactor=int(self.arcsin_cofactor)
        )

    def remove_outliers_method(self, adata, threshold=3.0, method="zscore"):
        """Detect and remove outliers from intensity values."""
        if method == "zscore":
            z_scores = np.abs(zscore(adata.X, axis=0))
            mask = (z_scores < threshold).all(axis=1)
        elif method == "iqr":
            q1 = np.percentile(adata.X, 25, axis=0)
            q3 = np.percentile(adata.X, 75, axis=0)
            iqr = q3 - q1
            mask = ((adata.X >= (q1 - 1.5 * iqr)) & (adata.X <= (q3 + 1.5 * iqr))).all(
                axis=1
            )
        else:
            raise ValueError("Method should be 'zscore' or 'iqr'.")

        return adata[mask, :]

    def generate_combination_obs(self):
        """Generate observation combinations for grouping analyses."""
        base_columns = [
            "Cell_type",
            "EXP",
            "ID",
            "Time_point",
            "Condition",
            "Count",
        ]

        valid_base_columns = [
            col
            for col in base_columns
            if col in self.adata.obs.columns and self.adata.obs[col].nunique() > 1
        ]

        if not valid_base_columns:
            self.log.error("No valid base columns with more than one unique value.")
            return []

        col_list = valid_base_columns.copy()

        for r in [2, 3]:
            for combo in combinations(valid_base_columns, r):
                new_col_name = "_".join(combo)
                self.adata.obs[new_col_name] = self.adata.obs[combo[0]].astype(str)
                for col in combo[1:]:
                    self.adata.obs[new_col_name] += "_" + self.adata.obs[col].astype(str)

                col_list.append(new_col_name)
                self.log.info(f"Generated combination: {new_col_name}")

        return col_list

    def _get_obs_value(self, info_file, column, sample_name):
        value = info_file[column].loc[info_file["Sample"] == sample_name]
        return "".join(e for e in value.to_string().split()[-1] if e.isalnum())
