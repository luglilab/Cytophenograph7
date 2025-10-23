"""File IO helpers for data import."""

from pathlib import Path
from typing import List

import pandas as pd
from fcsy import DataFrame


class IOMixin:
    """Provide IO helpers for reading CSV and FCS inputs."""

    def import_all_event(self) -> List[str]:
        """Return all files within the input folder matching the requested type."""
        folder = Path(self.input_folder).expanduser().resolve()
        if not folder.exists():
            raise FileNotFoundError(f"Input folder does not exist: {folder}")

        filetype = str(getattr(self, "filetype", "CSV")).upper()
        expected_suffix = ".csv" if filetype == "CSV" else ".fcs"

        return sorted(
            str(path)
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() == expected_suffix
        )

    def create_df(self, path_csv_file):
        df = pd.read_csv(path_csv_file, header=0)

        if self.downsampling == "Balanced" and self.cellnumber < df.shape[0]:
            df = df.sample(n=int(self.cellnumber), random_state=42, ignore_index=True)

        df.index = self._generate_barcode(df, path_csv_file)
        return df

    def read_fcs(self, path_fcs_file):
        df = DataFrame.from_fcs(path_fcs_file, channel_type="multi")
        df.columns = df.columns.map(" :: ".join)
        df.columns = df.columns.str.replace("[\\\",\']", "", regex=True)
        df.columns = df.columns.str.rstrip(": ")

        if self.downsampling == "Balanced" and self.cellnumber < df.shape[0]:
            df = df.sample(n=int(self.cellnumber), random_state=42, ignore_index=True)

        df.index = self._generate_barcode(df, path_fcs_file)
        return df

    def _generate_barcode(self, df, file_path):
        base_name = Path(file_path).stem
        return [f"{base_name}_{i}" for i in range(1, df.shape[0] + 1)]
