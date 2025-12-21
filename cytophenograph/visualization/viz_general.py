import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
import scanpy as sc
from pandas.api.types import is_categorical_dtype
from matplotlib.backends.backend_pdf import PdfPages
import math

class VizGeneral:

    def plot_dotplot(self):
        mpl.rcParams.update({"grid.linestyle": ""})
        dot_folder = os.path.join(self.output_folder, "Dotplot")
        self.createdir(dot_folder)
        # ---- Standard dotplots from categorical obs columns ----
        for feature in self.adata.obs.columns:
            col = self.adata.obs[feature]
            if not is_categorical_dtype(col):
                continue
            n_cat = len(col.cat.categories)
            if not (1 < n_cat < 12):
                continue
            # fig, ax = plt.subplots(1, 1, figsize=(10, 10))
            sc.settings.figdir = dot_folder
            sc.pl.dotplot(
                self.adata,
                self.adata.var_names,
                groupby=feature,
                expression_cutoff=0.5,
                standard_scale="var",
                layer="scaled01",
                colorbar_title="MFI",
                dendrogram=True,
                save=f"Dotplot_{feature}.pdf"
                # ax=ax,
            )
            # plt.tight_layout()
            #outp = os.path.join(dot_folder, f"Dotplot_{feature}.pdf")
            #plt.savefig(outp, dpi=self.dpi, bbox_inches="tight", format="pdf")
            #plt.close()

        # ---- Extra dotplot for pheno_leiden if present ----
        if "pheno_leiden" in self.adata.obs.columns:
            #fig, ax = plt.subplots(1, 1, figsize=(10, 10))
            sc.settings.figdir = dot_folder
            sc.pl.dotplot(
                self.adata,
                self.adata.var_names,
                groupby="pheno_leiden",
                expression_cutoff=0.5,
                standard_scale="var",
                layer="scaled01",
                colorbar_title="MFI",
                dendrogram=True,
                #ax=ax,
                save=f"Dotplot_{self.tool}.pdf"
            )
            #plt.tight_layout()
            #outp = os.path.join(dot_folder, f"Dotplot_{self.tool}.pdf")
            #plt.savefig(outp, dpi=self.dpi, bbox_inches="tight", format="pdf")
            #plt.close()
    def _build_color_mapping(self, feature: str) -> dict:
        """
        Returns a dict {level: color} for the given feature.
        Prefers `adata.uns[f"{feature}_colors"]`. Accepts either:
          - list of colors aligned with `adata.obs[feature].cat.categories`
          - dict {level: color}
        Falls back to a Matplotlib palette if missing/mismatched.
        """
        col = self.adata.obs[feature]

        # Make sure it's categorical so .cat.categories works
        if not is_categorical_dtype(col):
            col = col.astype("category")
            self.adata.obs[feature] = col

        levels = list(col.cat.categories.astype(str))

        key = f"{feature}_colors"
        mapping: dict[str, str] = {}

        # 1) dict mapping directly provided
        if key in self.adata.uns and isinstance(self.adata.uns[key], dict):
            mapping = {str(k): str(v) for k, v in self.adata.uns[key].items()}

        # 2) list/tuple aligned to categories
        elif key in self.adata.uns and isinstance(self.adata.uns[key], (list, tuple)):
            raw_colors = list(self.adata.uns[key])
            if len(raw_colors) == len(levels):
                mapping = {lvl: raw_colors[i] for i, lvl in enumerate(levels)}
            else:
                # Length mismatch — best-effort zip; rest get fallback
                mapping = {
                    lvl: raw_colors[i]
                    for i, lvl in enumerate(levels)
                    if i < len(raw_colors)
                }

        # 3) Fill any missing levels with a deterministic fallback palette
        if len(mapping) < len(levels):
            cmap = mpl.cm.get_cmap("tab20")
            for i, lvl in enumerate(levels):
                if lvl not in mapping or not mapping[lvl]:
                    mapping[lvl] = mpl.colors.rgb2hex(cmap(i % cmap.N))

        return mapping

    def boxplots_proportions_over_obs(
        self,
        cell_type_col="pheno_leiden",
        sample_col="Sample",
        outdir_name="BOXPLOT_FREQUENCY",
        min_levels=2,
        max_levels=6,
        dpi=300):
        mpl.rcParams.update({"grid.linestyle": ""})
        for needed in (cell_type_col, sample_col):
            if needed not in self.adata.obs.columns:
                self.log.error(f"`{needed}` not found in adata.obs")

        self.BOXPLOT_folder = os.path.join(self.output_folder, outdir_name)
        self.createdir(self.BOXPLOT_folder)
        out_dir = self.BOXPLOT_folder

        ct = self.adata.obs[cell_type_col].astype(str)
        sm = self.adata.obs[sample_col].astype(str)
        counts = (
            self.adata.obs.assign(__ct=ct, __sm=sm)
            .groupby(["__sm", "__ct"]).size().unstack(fill_value=0)
        )
        if counts.shape[0] == 0 or counts.shape[1] == 0:
            self.log.error(
                "Empty counts table—check your 'cell_type_col' and 'sample_col'."
            )

        props = counts.div(counts.sum(axis=1), axis=0)

        for feature in self.adata.obs.columns:
            if feature in {cell_type_col, sample_col, "cluster"}:
                continue

            s = self.adata.obs[feature]
            if pd.api.types.is_numeric_dtype(s):
                continue

            # basic cardinality filter
            levels = s.astype(str).unique().tolist()
            n_levels = len(levels)
            if not (min_levels <= n_levels <= max_levels):
                continue

            color_key = f"{feature}_colors"

            # ensure we have some palette stored in .uns (as before)
            if color_key not in self.adata.uns:
                if getattr(self, "runtime", None) == "Clustering":
                    if n_levels > 1:
                        self.adata.uns[color_key] = self._categorical_palette(
                            n_levels,
                            kind="feature",
                        )
                else:
                    # if not Clustering, keep old behavior (skip this feature)
                    continue

            # --- use the same mapping as in the barplots ---
            color_map = self._build_color_mapping(feature)

            # Keep only levels that are actually present and have a defined color
            present_levels = sorted(set(s.astype(str)))
            hue_order = [lvl for lvl in present_levels if lvl in color_map]

            # palette is a direct mapping level -> color, consistent with barplots
            palette = {lvl: color_map[lvl] for lvl in hue_order}
            # ------------------------------------------------

            sample_to_feat = (
                pd.DataFrame({sample_col: sm, feature: s.astype(str)})
                .drop_duplicates(subset=[sample_col], keep="first")
                .set_index(sample_col)[feature]
            )
            feat_series = sample_to_feat.reindex(props.index)
            mask = feat_series.notna()
            if mask.sum() == 0:
                continue

            props_use = props.loc[mask]
            feat_use = feat_series.loc[mask]

            long = (
                props_use.assign(**{feature: feat_use.values})
                .reset_index(names=sample_col)
                .melt(
                    id_vars=[sample_col, feature],
                    var_name="Cell type",
                    value_name="Proportion",
                )
                .dropna(subset=["Proportion"])
            )
            if long.empty:
                continue

            n_ct = props_use.shape[1]
            fig_w = min(max(8, 0.6 * n_ct), 24)
            fig_h = 5
            plt.figure(figsize=(fig_w, fig_h))

            order = self._natural_sort_labels(props_use.columns.astype(str))

            ax = sns.boxplot(
                data=long,
                x="Cell type",
                y="Proportion",
                hue=feature,
                order=order,
                hue_order=hue_order,
                palette=palette,
                fliersize=2,
                linewidth=1,
            )
            ax.set_xlabel("Cell type")
            ax.set_ylabel("Proportion")
            ax.set_ylim(0, min(1.0, long["Proportion"].max() * 1.1))
            ax.set_title(f"Proportions by {feature}")
            if n_ct > 12:
                ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="right")
            sns.despine()
            plt.tight_layout()
            safe = "".join(
                c if c.isalnum() or c in ("-", "_") else "_" for c in feature
            )
            out_pdf = os.path.join(out_dir, f"{safe}.pdf")
            plt.grid(False)
            plt.savefig(out_pdf, dpi=dpi, bbox_inches="tight")
            plt.close()
    def save_all_density_plot(self):
        density_plot_folder = os.path.join(self.output_folder, "DensityPlot")
        self.createdir(density_plot_folder)
        sc.settings.figdir = density_plot_folder

        # number of markers (genes)
        num_plots = len(self.adata.var_names)
        col_wrap = math.ceil(math.sqrt(num_plots))

        # loop over obs columns and make one plot per valid categorical feature
        for feature in self.adata.obs.columns:
            col = self.adata.obs[feature]

            # 1) must be categorical
            if not is_categorical_dtype(col):
                continue

            # 2) number of categories between 2 and 11
            n_cat = len(col.cat.categories)
            if not (1 < n_cat < 12):
                continue

            # --- NEW: get palette for this feature's categories ----------------
            # using the same machinery as UMAP clusters
            palette = self._categorical_palette(n_cat, kind="cluster")
            # -------------------------------------------------------------------

            # build data frame for this feature only
            data_plot = self.adata[:, self.adata.var_names].to_df(layer="raw_value")
            data_plot[feature] = col

            # keep only numeric marker columns as value_vars
            numeric_markers = data_plot.select_dtypes(include=[np.number]).columns

            data_plot_melt = data_plot.melt(
                id_vars=feature,
                value_vars=numeric_markers,
                var_name="variable",
                value_name="value",
            )

            g = sns.FacetGrid(
                data_plot_melt,
                col="variable",
                hue=feature,
                col_wrap=col_wrap,
                sharey=False,
                sharex=False,
                palette=palette,  # <- use your palette here
            )
            g.map(sns.kdeplot, "value", fill=True)
            g.set_titles("{col_name}")
            g.set(yticks=[])
            g.set_axis_labels("", "")
            g.add_legend(
                bbox_to_anchor=(0.5, -0.05),  # center bottom
                loc="lower center",
                ncol=min(6, n_cat)  # multi-column legend (optional)
            )
            g.fig.text(0, 0.5, "Density", va="center", ha="center", rotation="vertical")
            g.fig.tight_layout()

            out_file = os.path.join(density_plot_folder, f"DensityPlot_{feature}.pdf")
            g.savefig(out_file)