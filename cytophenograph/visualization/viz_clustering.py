# viz_clustering.py

import os
import re
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import matplotlib as mpl
import matplotlib.pyplot as plt
import marsilea as ma
import marsilea.plotter as mp

from ..utility.PaletteClass import *


class VizClustering:
    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def createdir(self, path: str):
        os.makedirs(path, exist_ok=True)

    # ------------------------------------------------------------------
    # MATRIXPLOT
    # ------------------------------------------------------------------
    def matrixplot(self):
        self.setup_matrixplot_directory()
        self.plot_matrixplot_feature("pheno_leiden", "Matrixplot_mean_z_score")

    def setup_matrixplot_directory(self):
        self.matrixplot_folder = os.path.join(self.output_folder, "HEATMAP")
        os.makedirs(self.matrixplot_folder, exist_ok=True)
        sc.settings.figdir = self.matrixplot_folder

    def plot_matrixplot_feature(self, feature, file_prefix):
        M = self.compute_mfi_matrix(
            cluster_key=feature,
            layer="raw_value",
            use_raw=False,
            agg="mean",
            natural_sort=True,
        )
        # ----------------------------------------------------------------------
        M_z = (M - M.mean(axis=0)) / M.std(axis=0, ddof=0)
        M_z_clipped = M_z.clip(lower=-2.0, upper=2.0).fillna(0)
        # ----------------------------------------------------------------------
        h = ma.Heatmap(
            M_z_clipped.values,
            linewidth=0.5,
            cmap="RdBu_r",
            vmin=-2.0,
            vmax=2.0,
            name="main",
            label_loc="center",
            label="Mean Expression\n       in group",
        )
        # ----------------------------------------------------------------------
        h.add_left(mp.Labels(M_z_clipped.index.astype(str)))
        h.add_dendrogram("left", method="complete", metric="correlation")
        h.add_dendrogram("top", method="complete", metric="correlation")
        # ----------------------------------------------------------------------
        h.add_bottom(mp.Labels(M_z_clipped.columns.astype(str)), pad=0.10)
        h.add_legends(box_padding=2, stack_size=4)
        # --- 7. render ------------------------------------------------------------
        h.render()
        # ----------------------------------------------------------------------
        outfile = os.path.join(self.matrixplot_folder, f"{file_prefix}.pdf")
        h.save(outfile,
               bbox_inches="tight")
        outfile = os.path.join(self.matrixplot_folder, f"{file_prefix}.svg")
        h.save(outfile,
               bbox_inches="tight")
        # ----------------------------------------------------------------------
        M_scaled = (M - M.min()) / (M.max() - M.min())
        M_scaled = M_scaled.fillna(0.0)
        # ----------------------------------------------------------------------
        h = ma.Heatmap(
            M_scaled.values,
            linewidth=0.5,
            cmap="Blues",
            vmin=0,
            vmax=1,
            name="main",
            label_loc="center",
            label="Column scaled\nexpression",
        )
        # ----------------------------------------------------------------------
        h.add_left(mp.Labels(M_scaled.index.astype(str)))
        h.add_dendrogram("left", method="average", metric="euclidean")
        h.add_dendrogram("top", method="average", metric="euclidean")
        # ----------------------------------------------------------------------
        h.add_bottom(mp.Labels(M_scaled.columns.astype(str)), pad=0.10)
        # ----------------------------------------------------------------------
        h.add_legends(box_padding=2, stack_size=4)
        # ----------------------------------------------------------------------
        h.render()
        # ----------------------------------------------------------------------
        outfile = os.path.join(self.matrixplot_folder, f"{file_prefix}_column_scaled_expression.pdf")
        h.save(outfile,
               bbox_inches="tight")

    # ------------------------------------------------------------------
    # COLOR HELPERS (palettes from PaletteClass import *)
    # ------------------------------------------------------------------
    def _build_color_mapping(self, feature: str) -> dict:
        """
        Read user-provided colors for `feature` from adata.uns[f"{feature}_colors"].
        Accepts:
          - dict {level: color}
          - list aligned to adata.obs[feature].cat.categories
        Does NOT auto-fill missing colors.
        """
        key = f"{feature}_colors"

        if key in self.adata.uns and isinstance(self.adata.uns[key], dict):
            return {str(k): str(v) for k, v in self.adata.uns[key].items()}

        if key in self.adata.uns and isinstance(self.adata.uns[key], (list, tuple)):
            levels = list(self.adata.obs[feature].cat.categories.astype(str))
            pal = list(self.adata.uns[key])
            return {levels[i]: str(pal[i]) for i in range(min(len(levels), len(pal)))}

        return {}

    def _colors_in_order(self, values, mapping: dict):
        """
        Return color list aligned to `values` order.
        Uses mapping when present; fills missing using sc_color_16/28/102 (no mpl palettes).
        Avoids reusing colors already used by mapping when possible.
        """
        values = list(pd.Index(values).astype(str))
        mapping = {str(k): str(v) for k, v in (mapping or {}).items()}
        n = len(values)

        if n <= len(sc_color_16):
            base = list(sc_color_16)
        elif n <= len(sc_color_28):
            base = list(sc_color_28)
        elif n <= len(sc_color_102):
            base = list(sc_color_102)
        else:
            base = self._resolve_palette(sc_color_102, n)

        used = {mapping[v] for v in values if v in mapping and mapping[v]}
        base = [c for c in base if c not in used]
        if not base:
            base = self._resolve_palette(sc_color_102, n)

        it = iter(base)
        out = []
        for v in values:
            col = mapping.get(v)
            if not col:
                try:
                    col = next(it)
                except StopIteration:
                    it = iter(self._resolve_palette(sc_color_102, n))
                    col = next(it)
            out.append(col)
        return out

    def _cluster_color_list(self, cluster_index, groupby: str = "pheno_leiden"):
        """
        Return cluster colors aligned to cluster_index (by cluster name).
        Respects adata.uns[f"{groupby}_colors"] if present and aligned to
        adata.obs[groupby].cat.categories.
        """
        clusters = list(pd.Index(cluster_index).astype(str))
        key = f"{groupby}_colors"

        # category order for mapping colors
        if groupby in self.adata.obs and pd.api.types.is_categorical_dtype(self.adata.obs[groupby]):
            cats = list(self.adata.obs[groupby].cat.categories.astype(str))
        else:
            cats = sorted(set(self.adata.obs[groupby].astype(str))) if groupby in self.adata.obs else clusters

        if key in self.adata.uns and isinstance(self.adata.uns[key], (list, tuple)):
            pal = list(self.adata.uns[key])
            if len(pal) >= len(cats):
                cat2col = {cats[i]: str(pal[i]) for i in range(len(cats))}
                # fallback if some cluster not in cats (shouldn't happen, but safe)
                fallback = self._colors_in_order(clusters, {})
                fb_it = iter(fallback)
                return [cat2col.get(c, next(fb_it)) for c in clusters]

        # fallback using internal palettes
        return self._colors_in_order(clusters, {})

    # ------------------------------------------------------------------
    # FREQUENCY BARPLOTS
    # ------------------------------------------------------------------
    def plot_frequency_combined(self):
        """
        For each categorical feature in adata.obs (excluding groupby), create:
          - Normalized within-cluster (row-normalized) + raw counts (Y=clusters)
          - Normalized within-feature (col-normalized) + raw counts (Y=feature levels)

        Robust against dendrogram crashes:
          - uses observed=True to avoid zero-only combinations
          - removes unused categories
          - drops all-zero rows/cols
          - adds dendrogram only when >=2 items and matrix is finite
        """
        if getattr(self, "runtime", None) == "UMAP":
            return

        mpl.rcParams.update({"grid.linestyle": ""})
        dpi = getattr(self, "dpi", 300)

        # Use a copy label column if you like
        self.adata.obs["Cluster"] = self.adata.obs["pheno_leiden"]
        groupby = "Cluster"

        self.FREQUENCY_folder = os.path.join(self.output_folder, "BARPLOT_FREQUENCY")
        self.createdir(self.FREQUENCY_folder)

        # Ensure groupby categorical and remove unused categories
        self.adata.obs[groupby] = self.adata.obs[groupby].astype("category")
        self.adata.obs[groupby] = self.adata.obs[groupby].cat.remove_unused_categories()

        for feature in self.adata.obs.columns:
            if feature in {groupby, "pheno_leiden"}:
                continue

                # EXCLUDE if feature values are identical to Cluster or pheno_leiden
            if self.adata.obs[feature].astype(str).equals(self.adata.obs[groupby].astype(str)):
                continue

            if self.adata.obs[feature].astype(str).equals(self.adata.obs["pheno_leiden"].astype(str)):
                continue

            # Only categorical features with reasonable cardinality
            try:
                self.adata.obs[feature] = self.adata.obs[feature].astype("category")
                self.adata.obs[feature] = self.adata.obs[feature].cat.remove_unused_categories()
            except Exception:
                continue

            n_unique = self.adata.obs[feature].nunique(dropna=True)
            if not (1 < n_unique < 25):
                continue

            # counts: rows = clusters, cols = feature levels
            counts = (
                self.adata.obs
                .groupby([groupby, feature], observed=True)  # IMPORTANT
                .size()
                .unstack(fill_value=0)
            )

            # Drop all-zero rows/cols (dendrogram hates degenerate input)
            counts = counts.loc[counts.sum(axis=1) > 0, counts.sum(axis=0) > 0]

            # If too small after cleanup, skip (dendrogram needs >=2; also plots become trivial)
            if counts.shape[0] < 2 or counts.shape[1] < 2:
                continue

            # Normalizations
            row_prop = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
            col_prop = counts.div(counts.sum(axis=0).replace(0, np.nan), axis=1).fillna(0)

            # Make absolutely sure there are no inf/nan
            counts_safe = counts.replace([np.inf, -np.inf], 0).fillna(0)
            row_prop = row_prop.replace([np.inf, -np.inf], 0).fillna(0)
            col_prop = col_prop.replace([np.inf, -np.inf], 0).fillna(0)

            # Colors
            fmap = self._build_color_mapping(feature)
            fcols = self._colors_in_order(counts_safe.columns, fmap)

            # clusters palette: align by 'Cluster' categories, but the uns colors likely are for pheno_leiden
            # If you store colors in adata.uns["pheno_leiden_colors"], use groupby="pheno_leiden"
            # If you store colors in adata.uns["Cluster_colors"], set that accordingly.
            ccols = self._cluster_color_list(counts_safe.index, groupby="pheno_leiden")

            outdir = os.path.join(self.FREQUENCY_folder, feature)
            self.createdir(outdir)

            # ============================================================
            # NORMAL (Y = clusters) - normalized + raw counts
            # ============================================================

            # ---- Normalized (within cluster) ----
            try:
                sb = mp.StackBar(
                    row_prop.T,
                    colors=fcols,
                    orient="h",
                    width=0.8,
                    linewidth=0,
                    value_size=1,
                    legend_kws=dict(title=feature, ncol=2),
                )
                cb = ma.ClusterBoard(row_prop.values, width=5, height=5, margin=0.2)
                cb.add_layer(sb)
                cb.add_left(mp.Labels(row_prop.index.astype(str)), size=0.5, pad=0.2)

                # dendrogram only if valid
                if row_prop.shape[0] >= 2 and np.isfinite(row_prop.values).all():
                    cb.add_dendrogram("left", add_meta=False, linewidth=1, size=0.6)

                cb.add_legends()
                cb.render()

                plt.savefig(
                    os.path.join(outdir, f"{feature}_within_cluster_normalized.pdf"),
                    bbox_inches="tight",
                    dpi=dpi,
                    format="pdf"
                )
                # plt.savefig(
                #     os.path.join(outdir, f"{feature}_within_cluster_normalized.svg"),
                #     bbox_inches="tight",
                #     dpi=dpi,
                #     format="svg"
                # )
                plt.close()
            except Exception:
                plt.close("all")

            # ---- RAW counts (within cluster) ----
            try:
                sb = mp.StackBar(
                    counts_safe.T,
                    colors=fcols,
                    orient="h",
                    width=0.8,
                    linewidth=0,
                    value_size=1,
                    legend_kws=dict(title=feature, ncol=2),
                )
                cb = ma.ClusterBoard(counts_safe.values, width=5, height=5, margin=0.2)
                cb.add_layer(sb)
                cb.add_left(mp.Labels(counts_safe.index.astype(str)), size=0.5, pad=0.2)
                cb.add_legends()
                cb.render()

                plt.savefig(
                    os.path.join(outdir, f"{feature}_within_cluster_rawcounts.pdf"),
                    bbox_inches="tight",
                    dpi=dpi,
                    format="pdf"
                )
                # plt.savefig(
                #     os.path.join(outdir, f"{feature}_within_cluster_rawcounts.svg"),
                #     bbox_inches="tight",
                #     dpi=dpi,
                #     format="svg"
                # )
                plt.close()
            except Exception:
                plt.close("all")

            # ============================================================
            # INVERTED (Y = feature levels) - normalized + raw counts
            # ============================================================

            # ---- Normalized (within feature) ----
            try:
                sb = mp.StackBar(
                    col_prop,
                    colors=ccols,
                    orient="h",
                    width=0.8,
                    linewidth=0,
                    value_size=1,
                    legend_kws=dict(title=groupby, ncol=2, columnspacing=1.0, handletextpad=0.4),
                )
                cb = ma.ClusterBoard(col_prop.T.values, width=5, height=5, margin=0.2)
                cb.add_layer(sb)
                cb.add_left(mp.Labels(col_prop.columns.astype(str)), size=0.5, pad=0.2)

                if col_prop.shape[1] >= 2 and np.isfinite(col_prop.T.values).all():
                    cb.add_dendrogram("right", add_meta=False, linewidth=1, size=0.6)

                cb.add_legends()
                cb.render()

                plt.savefig(
                    os.path.join(outdir, f"{feature}_within_feature_normalized.pdf"),
                    bbox_inches="tight",
                    dpi=dpi,
                    format="pdf"
                )
                plt.close()
                if feature == "Sample":
                    plt.savefig(
                        os.path.join(outdir, f"{feature}_within_feature_normalized.svg"),
                        bbox_inches="tight",
                        dpi=dpi,
                        format="svg"
                    )
                plt.close()
            except Exception:
                plt.close("all")

            # ---- RAW counts (within feature) ----
            try:
                sb = mp.StackBar(
                    counts_safe,
                    colors=ccols,
                    orient="h",
                    width=0.8,
                    linewidth=0,
                    value_size=1,
                    legend_kws=dict(title=groupby, ncol=2, columnspacing=1.0, handletextpad=0.4),
                )
                cb = ma.ClusterBoard(counts_safe.T.values, width=5, height=5, margin=0.2)
                cb.add_layer(sb)
                cb.add_left(mp.Labels(counts_safe.columns.astype(str)), size=0.5, pad=0.2)
                cb.add_legends()
                cb.render()

                plt.savefig(
                    os.path.join(outdir, f"{feature}_within_feature_rawcounts.pdf"),
                    bbox_inches="tight",
                    dpi=dpi,
                    format="svg"
                )
                plt.close()
                if feature == "Sample":
                    plt.savefig(
                        os.path.join(outdir, f"{feature}_within_feature_rawcounts.svg"),
                        bbox_inches="tight",
                        dpi=dpi,
                    )
                plt.close()
            except Exception:
                plt.close("all")
        if "Cluster" in self.adata.obs.columns:
            del self.adata.obs["Cluster"]

    # ------------------------------------------------------------------
    # MFI MATRIX
    # ------------------------------------------------------------------
    def compute_mfi_matrix(
        self,
        cluster_key="pheno_leiden",
        layer=None,
        use_raw=False,
        agg="mean",
        natural_sort=True,
    ):
        if cluster_key not in self.adata.obs.columns:
            self.log.error(f"'{cluster_key}' not found in adata.obs")

        if use_raw:
            if self.adata.raw is None:
                self.log.error("use_raw=True but adata.raw is None.")
            X = self.adata.raw.X
            var_names = self.adata.raw.var_names
        else:
            X = self.adata.layers[layer] if layer else self.adata.X
            var_names = self.adata.var_names

        if sp.issparse(X):
            X = X.toarray()
        X = np.asarray(X, dtype=float)

        df = pd.DataFrame(X, columns=var_names, index=self.adata.obs_names)
        df[cluster_key] = self.adata.obs[cluster_key].astype(str)

        if agg == "mean":
            M = df.groupby(cluster_key, sort=False)[var_names].mean()
        elif agg == "median":
            M = df.groupby(cluster_key, sort=False)[var_names].median()
        else:
            self.log.error("agg must be 'mean' or 'median'")
            M = df.groupby(cluster_key, sort=False)[var_names].mean()

        if natural_sort:
            def nk(s: str):
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]
            M = M.loc[sorted(M.index.tolist(), key=nk)]

        return M

    # ------------------------------------------------------------------
    # PALETTE RESOLVER
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_palette(pal, n):
        pal = np.asarray(pal)
        if len(pal) < n:
            pal = np.tile(pal, int(np.ceil(n / len(pal))))
        return list(pal[:n])
