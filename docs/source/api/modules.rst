.. _api-reference:

API reference
=============

The following sections document the public modules exposed by the
:mod:`cytophenograph` package. The API is organised into subpackages for working
with clustering, data import/export, grouping, trajectory analysis, and
visualisation utilities.

Top-level shortcuts
-------------------

The package exposes convenience imports at the top level for the most common
classes:

- :class:`cytophenograph.DataImporter`
- :class:`cytophenograph.Clustering`
- :class:`cytophenograph.Grouping`
- :class:`cytophenograph.Exporting`
- :class:`cytophenograph.Visualization`
- :class:`cytophenograph.StreamTrajectory`

Subpackages
-----------

.. toctree::
   :maxdepth: 1

   clustering
   data_import
   data_export
   grouping
   trajectory
   utility
   visualization
