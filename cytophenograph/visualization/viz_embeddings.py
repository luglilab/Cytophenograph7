import math
import os
import re
import warnings
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
from ..utility.LogClass import LoggerSetup
from ..utility.PaletteClass import *   # needs sc_color, cet_g_bw, etc.
warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

class VizEmbeddings:
    """
    Helper class to generate tables and embedding-based visualizations
    (UMAP, PACMAP, etc.) from an AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data matrix.
    output_folder : str
        Base output directory where all results will be saved.
    analysis_name : str
        Base name used for saving CSV and plots.
    dimensionality_reduction : str, default "UMAP"
        Name of the embedding / DR method. Used for:
        - obsm key: "X_<lowercase name>"
        - folder names
        - plot titles
    runtime : {"Full", "UMAP", "Clustering"}, default "Full"
        Controls which data are used and which plots are generated.
    feattoplot : list of str, optional
        List of `.obs` columns to generate categorical plots for.
        If None, no feature plots are generated unless you set it later.
    tool : str, default "embedding"
        Short label used in filenames.
    dpi : int, default 300
        DPI for saved matplotlib figures.
    feature_palette : list, array, callable, optional
        Palette for categorical features.
        - list/array: list of colors; will be truncated/repeated to match n.
        - callable: function n -> list of n colors.
    cluster_palette : list, array, callable, optional
        Palette for cluster labels (e.g. `pheno_leiden`).
    """

    def __init__(
        self,
        adata,
        output_folder,
        analysis_name,
        dimensionality_reduction="UMAP",
        runtime="Full",
        feattoplot=None,
        tool="embedding",
        dpi=300,
        feature_palette=None,
        cluster_palette=None,
    ):
        self.adata = adata
        self.output_folder = output_folder
        self.analysis_name = analysis_name
        self.dimensionality_reduction = dimensionality_reduction
        self.runtime = runtime
        self.tool = tool
        self.dpi = dpi
        # features in .obs to plot as categorical
        self.feattoplot = feattoplot or []
        # default dot size for scatter-like plots
        self.dotsize = 20
        # optional palette hooks
        self.feature_palette = feature_palette
        self.cluster_palette = cluster_palette
        # paths will be set by setup_embedding_directories()
        self.base_folder = None
        self.cluster_folder = None
        self.marker_folder = None
        # temporary storage for concatenated table
        self.tmp_df = None
        self.log = LoggerSetup.setup_logging()
        sc.settings.set_figure_params(dpi=300, facecolor="white", dpi_save=330, figsize=(5, 5))

    # ------- Step 1: generation + save CSV -------
    def generation_concatenate(self):
        """
        Generate a combined expression/metadata table based on the selected runtime mode
        and save it as a CSV file.

        The function builds a DataFrame (`base_df`) containing gene-expression values
        from the AnnData object (`self.adata`). The exact structure depends on the
        `self.runtime` setting:

        Runtime modes
        -------------
        "Full"
            - Uses `adata.to_df()` to retrieve the fully processed expression matrix.
            - Also includes embedding coordinates (e.g. UMAP, PACMAP).
        "UMAP"
            - Uses `adata.X` (raw or minimally processed matrix) converted to a DataFrame.
            - Adds embedding coordinates.
        "Clustering"
            - Uses `adata.X` converted to a DataFrame.
            - Does NOT attach embedding coordinates.

        Metadata
        --------
        - A set of observation columns (`obs_cols`) is always appended.
        - In "Full" and "Clustering" modes, the `cluster` column is also included.

        Output
        ------
        - The merged table is stored in `self.tmp_df`
        - It is written to `{output_folder}/{analysis_name}.csv`

        If `self.runtime` does not match any expected mode, the function exits with no action.
        """
        # Observation columns to include for annotation
        self.log.warning("PART 3")
        obs_cols = ["Sample", "Cell_type", "EXP", "ID", "Time_point", "Condition"]

        # Mapping runtime → expected obs columns
        runtime_obs = {
            "Full": ["cluster", *obs_cols],        # include cluster in Full mode
            "UMAP": obs_cols,                      # no cluster needed for DR-only output
            "Clustering": ["cluster", *obs_cols],  # clustering mode also includes cluster column
        }

        # If runtime is not known, stop early
        if self.runtime not in runtime_obs:
            return

        # Base expression table
        base_df = (
            # Full mode: use the full AnnData to_df() export
            self.adata.to_df()
            if self.runtime == "Full"
            else
            # Otherwise: manually create DataFrame from adata.X
            pd.DataFrame(
                self.adata.X,
                columns=self.adata.var_names,
                index=self.adata.obs.index,
            ).astype(int)
        )

        # Add embedding coordinates (only for Full or UMAP runtime)
        if self.runtime in {"Full", "UMAP"}:
            emb_key = f"X_{self.dimensionality_reduction}"
            if emb_key not in self.adata.obsm:
                self.log.error(f"Embedding '{emb_key}' not found in adata.obsm")

            emb_df = pd.DataFrame(
                self.adata.obsm[emb_key],
                index=self.adata.obs_names,
                columns=[
                    f"{emb_key}_1",
                    f"{emb_key}_2",
                ],
            )
            base_df = base_df.merge(emb_df, left_index=True, right_index=True)

        # Store the intermediate result
        self.tmp_df = base_df

        # Merge with the appropriate metadata columns and save to CSV
        (
            self.tmp_df
            .merge(
                self.adata.obs[runtime_obs[self.runtime]],
                left_index=True,
                right_index=True,
            )
            .to_csv(
                os.path.join(self.output_folder, f"{self.analysis_name}.csv"),
                header=True,
                index=False,
            )
        )

    # ------- Step 2: directories for embedding plots -------
    def setup_embedding_directories(self):
        """
        Create and configure the directory structure used for saving
        embedding-based plots (e.g. UMAP, PACMAP).

        Uses `self.dimensionality_reduction` to build folders:
            <output_folder>/<EMBEDDING_NAME>/
            <output_folder>/<EMBEDDING_NAME>/<EMBEDDING_NAME>_cluster_and_features/
            <output_folder>/<EMBEDDING_NAME>/<EMBEDDING_NAME>_marker_expression/

        Side effects
        ------------
        - Creates the directories if they do not already exist.
        - Stores paths on `self`:
            self.base_folder
            self.cluster_folder
            self.marker_folder
        - Also attaches lowercased convenience attributes, e.g. for "UMAP":
            self.umap_folder
            self.umap_subfolder
            self.umap_subfolder2
        - Sets `sc.settings.figdir` to the "<EMBEDDING_NAME>_cluster_and_features" folder.
        """
        dr_name = self.dimensionality_reduction
        dr_name_lower = dr_name.lower()

        # Base folder and subfolders
        self.base_folder = os.path.join(self.output_folder, dr_name)
        self.cluster_folder = os.path.join(
            self.base_folder, f"{dr_name}_cluster_and_features"
        )
        self.marker_folder = os.path.join(
            self.base_folder, f"{dr_name}_marker_expression"
        )

        # Create all directories if they don't exist
        for path in (self.base_folder, self.cluster_folder, self.marker_folder):
            os.makedirs(path, exist_ok=True)

        # Dynamically attach attributes like self.umap_folder, self.pacmap_folder, etc.
        setattr(self, f"{dr_name_lower}_folder", self.base_folder)
        setattr(self, f"{dr_name_lower}_subfolder", self.cluster_folder)
        setattr(self, f"{dr_name_lower}_subfolder2", self.marker_folder)

        # Set default figure directory for Scanpy plots
        sc.settings.figdir = self.cluster_folder

    # ------- Step 3: high-level plotting entrypoint -------
    def plot_umap(self):
        """
        Main entry point for plotting embedding-based visualizations.

        For runtime in {"Full", "UMAP"}:
        - sets up directories
        - plots categorical features
        - plots grouped feature panels
        - scales data (hook)
        - plots expression layer (continuous)
        - plots cluster map if runtime == "Full"
        """
        if self.runtime not in ["Full", "UMAP"]:
            return
        self.setup_embedding_directories()
        # dot size already set in __init__, but can be changed here if needed
        self.dotsize = 30
        # categorical features, grouped panels, continuous expression
        self.plot_features()
        self.plot_feature_groups()
        self.scale_data()
        self.plot_expression_layer("scaled01")
        # cluster palette
        if self.runtime == "Full":
            n = int(self.adata.obs["pheno_leiden"].nunique())
            self.umap_palette = self._categorical_palette(n, kind="cluster")
            self.plot_umap_cluster()
    # ------- Step 4: cluster plots -------
    def plot_umap_cluster(self):
        sc.settings.figdir = self.cluster_folder
        basis = self.dimensionality_reduction

        if self.runtime == "Full":
            cluster_pdf = f"_{self.tool}_cluster_{basis}.pdf"
            legend_pdf = f"_{self.tool}_cluster_legend_on_data_{basis}.pdf"
            legend_svg = f"_{self.tool}_cluster_legend_on_data_{basis}.svg"

        elif self.runtime == "UMAP":
            cluster_pdf = f"_{basis}.pdf"
            legend_pdf = f"_legend_on_data_{basis}.pdf"
            legend_svg = f"_legend_on_data_{basis}.svg"

        else:
            # do nothing (or raise an error / log)
            return

        # Classic cluster plot
        sc.pl.embedding(
            self.adata,
            color="pheno_leiden",
            title=basis,
            palette=self.umap_palette,
            basis=basis,
            legend_fontoutline=2,
            show=False,
            frameon=False,
            legend_fontsize="xx-small",
            save=cluster_pdf,
        )

        # Cluster plot with legend "on data"
        sc.pl.embedding(
            self.adata,
            color="pheno_leiden",
            title=basis,
            palette=self.umap_palette,
            basis=basis,
            legend_loc="on data",
            legend_fontoutline=4,
            show=False,
            frameon=False,
            legend_fontsize="xx-small",
            save=legend_pdf,
        )

        # SVG version with outline
        sc.pl.embedding(
            self.adata,
            color="pheno_leiden",
            legend_fontoutline=4,
            show=False,
            add_outline=False,
            basis=basis,
            frameon=False,
            legend_loc="on data",
            title=basis,
            palette=self.umap_palette,
            legend_fontsize="xx-small",
            save=legend_svg,
        )

    # ------- Step 5: categorical feature plots -------
    def plot_features(self):
        """
        Plot each categorical feature in `self.feattoplot` as an embedding colored
        by that feature.
        """
        sc.settings.figdir = self.cluster_folder
        basis = self.dimensionality_reduction

        for feature, cats in self._iter_categorical_features():
            n = len(cats)
            if n <= 1:
                continue

            palette = self._categorical_palette(n, kind="feature")

            if self.runtime == "Full":
                save_name = f"_{self.tool}_{feature}.pdf"
            elif self.runtime == "UMAP":
                save_name = f"_{feature}.pdf"


            sc.pl.embedding(
                self.adata,
                color=feature,
                title=f"{basis} • {feature}",
                legend_fontoutline=2,
                show=False,
                frameon=False,
                na_in_legend=False,
                palette=palette,
                basis=basis,
                legend_fontsize="xx-small",
                save=save_name)

    def plot_feature_groups(self, max_panels=12, sort="natural"):
        """
        For each categorical feature, create ONE UMAP per group (category).
        Each group is plotted and saved as its own PDF.
        """

        def _natural_key(s: str):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]

        def _sanitize_filename(s: str) -> str:
            return re.sub(r"[^\w\-_.]+", "_", str(s))

        os.makedirs(self.cluster_folder, exist_ok=True)
        sc.settings.figdir = self.cluster_folder
        basis = self.dimensionality_reduction

        for feature, cats_all in self._iter_categorical_features(skip_numeric=True):
            cats_all = list(cats_all)
            if len(cats_all) <= 1:
                continue

            if sort == "freq":
                order = self.adata.obs[feature].value_counts().index.tolist()
            elif sort == "lex":
                order = sorted(cats_all)
            else:  # "natural"
                order = sorted(cats_all, key=_natural_key)

            self.adata.obs[feature] = pd.Categorical(
                self.adata.obs[feature], categories=order, ordered=True
            )

            groups_to_plot = order[:max_panels]

            for x in groups_to_plot:
                fig, ax = plt.subplots(figsize=(6, 6))

                sc.pl.embedding(
                    self.adata,
                    color=feature,
                    groups=[x],
                    ax=ax,
                    show=False,
                    basis=basis,
                    frameon=False,
                    na_in_legend=False,
                    title=f"{feature}: {x}",
                    legend_fontsize="xx-small",
                )

                plt.tight_layout()

                safe_group = _sanitize_filename(x)
                if self.runtime == "UMAP":
                    filename = f"{basis}_{feature}_{safe_group}_group.pdf"
                else:  # "Full" (and anything else you treat like Full)
                    filename = f"{basis}_{self.tool}_{feature}_{safe_group}_group.pdf"

                out_path = os.path.join(self.cluster_folder, filename)
                plt.savefig(out_path, bbox_inches="tight", dpi=getattr(self, "dpi", 300))
                plt.close(fig)

    # ------- Step 6: continuous expression layer -------
    def plot_expression_layer(self, layer):
        """
        Plot gene expression for all genes in the given `layer` on the embedding.
        """
        sc.settings.figdir = self.marker_folder
        # You should implement this to subset / downsample the adata for plotting if needed.
        self.subsample_adata_plotting()

        self._plot_expression(layer, suffix="")
    # ------- Helpers -------
    def _iter_categorical_features(self, *, skip_numeric=False):
        """
        Yield (feature_name, categories) for features in `self.feattoplot`
        that exist in `adata.obs` and are not excluded.
        """
        for feature in self.feattoplot:
            if feature not in self.adata.obs.columns or feature in {"cluster", "Sample"}:
                continue

            series = self.adata.obs[feature]
            if skip_numeric and pd.api.types.is_numeric_dtype(series):
                continue

            yield feature, series.astype("category").cat.categories
    def _categorical_palette(self, n, *, kind="feature"):
        """
        Return a list of n colors for categorical variables.

        Parameters
        ----------
        n : int
            Number of distinct categories.
        kind : {'feature', 'cluster'}
            Use 'cluster' for cluster labels, 'feature' for other obs fields.
        Palette resolution
        ------------------
        1. If user provided palette hook (`feature_palette` / `cluster_palette`):
           - list/array: truncated / repeated to length n
           - callable: pal(n) -> list of n colors
        2. Otherwise, fallback to:
           - sc_color_16  if n <= 16
           - sc_color_28  if 16 < n <= 28
           - sc_color_102 if 28 < n <= 102
           - repeat sc_color_102 if n > 102
        """
        # 1) user-provided palette hooks
        if kind == "cluster" and self.cluster_palette is not None:
            return self._resolve_palette(self.cluster_palette, n)
        if kind == "feature" and self.feature_palette is not None:
            return self._resolve_palette(self.feature_palette, n)
        # 2) fallback logic using your three palettes
        if n <= len(sc_color_16):
            base = sc_color_16
        elif n <= len(sc_color_28):
            base = sc_color_28
        elif n <= len(sc_color_102):
            base = sc_color_102
        else:
            # more categories than we have colors for: repeat the 102-color palette
            return self._resolve_palette(sc_color_102, n)
        # just take the first n colors from the chosen base palette
        return list(base[:n])

    @staticmethod

    def _resolve_palette(pal, n):
        """
        Turn `pal` into a list of length n.

        pal can be:
            - list/tuple/np.ndarray of colors
            - a callable: pal(n) -> list of colors
        """
        if callable(pal):
            return list(pal(n))
        pal = np.asarray(pal)
        if len(pal) < n:
            reps = int(np.ceil(n / len(pal)))
            pal = np.tile(pal, reps)
        return list(pal[:n])

    def _plot_expression(self, layer, suffix):
        """
        Internal helper: loop over all genes and plot their expression
        on the embedding using the given `layer`.
        """
        basis = self.dimensionality_reduction
        for gene in self.adata.var_names:
            sc.pl.embedding(
                self.adata,
                color=gene,
                title=gene,
                layer=layer,
                basis=basis,
                cmap="turbo",
                legend_fontoutline=1,
                show=False,
                frameon=False,
                # s=self.dotsize,
                na_in_legend=False,
                legend_fontsize='xx-small',
                save=f"_{gene}{suffix}.pdf")

    # ------- Stubs you can implement or override -------
    def scale_data(self):
        """
        Hook for scaling / transforming the data before plotting expression.
        Implement or override this in your pipeline as needed.
        """
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))
        self.adata.layers["scaled01"] = scaler.fit_transform(self.adata.X)

    def subsample_adata_plotting(self, n=5000, seed=42):
        """
        Hook for subsetting / downsampling `self.adata` for plotting,
        to speed up plotting on very large datasets.
        Implement or override this in your pipeline as needed.
        """
        np.random.seed(seed)
        idx = np.random.choice(self.adata.obs.index, size=min(n, len(self.adata.obs.index)), replace=False)
        self.adata_downsampled = self.adata[idx].copy()
