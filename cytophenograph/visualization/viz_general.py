import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
import scanpy as sc
from matplotlib.backends.backend_pdf import PdfPages

class VizGeneral:
    def plot_dotplot(self):
        mpl.rcParams.update({"grid.linestyle": ""})
        dot_folder = os.path.join(self.output_folder, "Dotplot")
        self.createdir(dot_folder)
        for feature in ["Condition", "EXP", "pheno_leiden"]:
            if feature not in self.adata.obs.columns:
                continue
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            sc.pl.dotplot(
                self.adata, self.adata.var_names, groupby=feature,
                expression_cutoff=0.5, standard_scale="var",
                layer="scaled01", colorbar_title="MFI",
                dendrogram=True, ax=ax
            )
            plt.tight_layout()
            outp = os.path.join(dot_folder, f"Dotplot_{feature}.pdf")
            plt.savefig(outp, dpi=self.dpi, bbox_inches="tight", format="pdf")
            plt.close()

    def boxplots_proportions_over_obs(
        self,
        cell_type_col="pheno_leiden",
        sample_col="Sample",
        outdir_name="BOXPLOT_FREQUENCY",
        min_levels=2,
        max_levels=6,
        dpi=300,
    ):
        mpl.rcParams.update({"grid.linestyle": ""})
        for needed in (cell_type_col, sample_col):
            if needed not in self.adata.obs.columns:
                raise KeyError(f"`{needed}` not found in adata.obs")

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
            raise ValueError("Empty counts table—check your 'cell_type_col' and 'sample_col'.")

        props = counts.div(counts.sum(axis=1), axis=0)

        for feature in self.adata.obs.columns:
            if feature in {cell_type_col, sample_col, "cluster"}:
                continue
            s = self.adata.obs[feature]
            if pd.api.types.is_numeric_dtype(s):
                continue

            levels = s.astype(str).unique().tolist()
            n_levels = len(levels)
            if not (min_levels <= n_levels <= max_levels):
                continue

            color_key = f"{feature}_colors"
            if color_key not in self.adata.uns:
                continue

            raw_colors = list(self.adata.uns[color_key])
            hue_order = levels
            palette = {lvl: raw_colors[i % len(raw_colors)] for i, lvl in enumerate(hue_order)}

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
                props_use
                .assign(**{feature: feat_use.values})
                .reset_index(names=sample_col)
                .melt(id_vars=[sample_col, feature], var_name="Cell type", value_name="Proportion")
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
                data=long, x="Cell type", y="Proportion",
                hue=feature, order=order, hue_order=hue_order,
                palette=palette, fliersize=2, linewidth=1
            )
            ax.set_xlabel("Cell type")
            ax.set_ylabel("Proportion")
            ax.set_ylim(0, min(1.0, long["Proportion"].max() * 1.1))
            ax.set_title(f"Proportions by {feature}")
            if n_ct > 12:
                ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="right")
            sns.despine()
            plt.tight_layout()
            safe = "".join(c if c.isalnum() or c in ("-","_") else "_" for c in feature)
            out_pdf = os.path.join(out_dir, f"{safe}.pdf")
            plt.grid(False)
            plt.savefig(out_pdf, dpi=dpi, bbox_inches="tight")
            plt.close()

    def remove_string_from_pdf_names(self):
        if self.runtime == "UMAP":
            folders = [getattr(self, "PACMAP_subfolder", None), getattr(self, "PACMAP_subfolder2", None)]
        else:
            folders = [getattr(self, "subfolder3", None),
                       getattr(self, "PACMAP_subfolder", None),
                       getattr(self, "PACMAP_subfolder2", None)]
        for folder_path in folders:
            if not folder_path or not os.path.isdir(folder_path):
                continue
            for filename in os.listdir(folder_path):
                if filename.endswith(".pdf") and "umap" in filename:
                    oldp = os.path.join(folder_path, filename)
                    newp = os.path.join(folder_path, filename.replace("umap", ""))
                    os.rename(oldp, newp)

    def save_all_density_plot(self):
        density_plot_folder = os.path.join(self.output_folder, "Density_plot")
        self.createdir(density_plot_folder)
        sc.settings.figdir = density_plot_folder
        for feature in self.feattoplot:
            if feature in {"cluster", "Sample"} or self.adata.obs[feature].nunique() <= 1:
                continue
            df = pd.DataFrame(self.adata.X, columns=self.adata.var_names)
            df[feature] = self.adata.obs[feature].astype(str).values
            num_vars = len(self.adata.var_names)
            cols = 5
            rows = int(np.ceil((num_vars + 1) / cols))
            fig, axes = plt.subplots(nrows=rows, ncols=cols, figsize=(cols*3, rows*3), constrained_layout=True)
            axes = axes.flatten()
            pal = sns.color_palette(n_colors=len(df[feature].unique()))
            for i, var in enumerate(self.adata.var_names):
                sns.kdeplot(data=df, x=var, hue=feature, palette=pal, common_norm=False,
                            fill=True, alpha=0.3, ax=axes[i])
                axes[i].set_title(var, fontsize=10)
                axes[i].set_xlabel(""); axes[i].set_ylabel("")
                axes[i].legend_.remove()
                axes[i].grid(False)
                axes[i].tick_params(axis="both", which="major", labelsize=7)
                axes[i].tick_params(axis="both", which="minor", labelsize=5)
            for i in range(len(axes)):
                if i > num_vars:
                    axes[i].axis("off")
            with PdfPages(os.path.join(density_plot_folder, f"DensityPlot_{feature}.pdf")) as pdf:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close()
