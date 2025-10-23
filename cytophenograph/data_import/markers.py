"""Marker list utilities for the data importer."""

import os
import sys


class MarkerMixin:
    """Handle marker list loading and validation."""

    def loadmarkers(self):
        """Read the marker list file and return the file path and name."""
        if os.path.exists(self.marker_list):
            return os.path.split(self.marker_list)

        self.log.error("Marker list file does not exist.")
        sys.exit(1)

    def checkmarkers(self):
        """Verify that requested markers are present in the dataset."""
        self.marker_array = [line.rstrip() for line in open(self.marker_list)]
        self.marker_array = [marker.split(":: ")[-1] for marker in self.marker_array]

        for marker in self.marker_array:
            if marker not in self.adata.var_names:
                self.log.error(f"Marker {marker} not found in Matrix.")
                sys.exit(1)

        return self.marker_array

    def splitmarker(self):
        """Return the list of markers to include in the analysis."""
        self.marker = self.adata.var_names.to_list()
        self.markertoinclude = [i for i in self.marker if i not in self.marker_array]
        return self.markertoinclude
