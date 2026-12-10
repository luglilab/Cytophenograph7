import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import networkx as nx
from pandas.api.types import is_string_dtype, is_numeric_dtype
import seaborn as sns
from .base import TrajectoryBase
from sklearn.preprocessing import MinMaxScaler

class TrajectoryViz(TrajectoryBase):
    """All plotting for trajectories and flat-tree/stream views."""

    # ---------- Simple branch plot ----------
    def plot_branches(self, n_components=None, comp1=0, comp2=1, comp3=2,
                      key_graph='epg', fig_size=None, pad=1.08, h_pad=1.0,
                      show_text=False, save_fig=False, fig_path=None,
                      fig_name='branches.pdf'):
        if fig_path is None:
            fig_path = self.output_folder
        fig_size = self.figsize if fig_size is None else fig_size

        if n_components is None:
            n_components = min(3, self.adata.obsm[self.dimensionality_reduction].shape[1])
        if n_components not in [2, 3]:
            self.log.error("n_components should be 2 or 3")

        epg = self.adata.uns['epg'] if key_graph == 'epg' else self.adata.uns[key_graph.split('_')[0] + '_epg']
        flat_tree = self.adata.uns['flat_tree'] if key_graph == 'epg' else self.adata.uns[key_graph.split('_')[0] + '_flat_tree']

        ft_node_pos = nx.get_node_attributes(flat_tree, 'pos')
        epg_node_pos = nx.get_node_attributes(epg, 'pos')

        fig = plt.figure(figsize=fig_size)
        ax_i = fig.add_subplot(1, 1, 1, projection='3d' if n_components == 3 else None)

        for edge_i in flat_tree.edges():
            branch_i_pos = np.array([epg_node_pos[i] for i in flat_tree.edges[edge_i]['nodes']])
            ax_i.plot(branch_i_pos[:, comp1], branch_i_pos[:, comp2], color='black')

        if show_text:
            for node_i in epg.nodes():
                ax_i.text(epg_node_pos[node_i][comp1], epg_node_pos[node_i][comp2], node_i,
                          color='black', fontsize=0.8 * plt.rcParams['font.size'], ha='left', va='bottom')

        ax_i.set_xlabel(f'Dim{comp1+1}', labelpad=-5, rotation=-15)
        ax_i.set_ylabel(f'Dim{comp2+1}', labelpad=0, rotation=45)
        if n_components == 3:
            ax_i.set_zlabel(f'Dim{comp3+1}', labelpad=5, rotation=90)
            ax_i.locator_params(axis='z', nbins=4)
        ax_i.locator_params(axis='x', nbins=4)
        ax_i.locator_params(axis='y', nbins=4)
        ax_i.tick_params(axis="x", pad=-4)
        ax_i.tick_params(axis="y", pad=-1)

        plt.tight_layout(pad=pad, h_pad=h_pad)
        if save_fig:
            plt.savefig(os.path.join(fig_path, fig_name), pad_inches=1, bbox_inches='tight')
        plt.close(fig)

    # ---------- High-level batch plotters ----------
    # def plot_stream_all(self):
    #     plot_stream_folder = os.path.join(self.Trajectory_folder, "Plot_stream")
    #     os.makedirs(plot_stream_folder, exist_ok=True)
    #     all_roots = list(set(nx.get_node_attributes(self.adata.uns['flat_tree'], 'label').values()))
    #     for root in all_roots:
    #         out = os.path.join(plot_stream_folder, root)
    #         os.makedirs(out, exist_ok=True)
    #         self.adata.obs['pheno_leiden'] = self.adata.obs['pheno_leiden'].astype(int).astype(str)
    #         pheno_order = sorted(self.adata.obs['pheno_leiden'].unique(), key=int)
    #         self.adata.obs['pheno_leiden'] = pd.Categorical(self.adata.obs['pheno_leiden'], categories=pheno_order,
    #                                                         ordered=True)
    #
    #         self.plot_stream(root=root, color=['pheno_leiden'],
    #                          fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_{self.typeclustering}.pdf")
    #         self.plot_stream(root=root, color=[f'S{root[-1]}_pseudotime'],
    #                          fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_pseudotime.pdf")
    #         for feat in self.feattoplot:
    #             if feat == "cluster": continue
    #             if feat in self.adata.obs and self.adata.obs[feat].nunique() > 1:
    #                 self.plot_stream(root=root, color=[feat],
    #                                  fig_path=out, fig_name=f"{self.analysis_name}_{root}_{feat}.pdf")
    #         for gene in self.adata.var.index:
    #             self.plot_stream(root=root, color=[gene],
    #                              fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_{gene}.pdf")

    def plot_flat_tree_all(self):
        base = os.path.join(self.Trajectory_folder, "Plot_flat_tree")
        os.makedirs(base, exist_ok=True)
        all_roots = list(set(nx.get_node_attributes(self.adata.uns['flat_tree'], 'label').values()))
        for root in all_roots:
            out = os.path.join(base, root)
            os.makedirs(out, exist_ok=True)
            self.adata.obs['pheno_leiden'] = self.adata.obs['pheno_leiden'].astype('str')
            self.plot_flat_tree(root=root, color=['pheno_leiden'],
                                fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_{self.typeclustering}.pdf")
            self.plot_flat_tree(root=root, color=[f'S{root[-1]}_pseudotime'],
                                fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_pseudotime.pdf")
            for feat in ['Cell_type', 'EXP', 'ID', 'Time_point', 'Condition', 'Count']:
                if feat in self.adata.obs and self.adata.obs[feat].nunique() > 1:
                    self.plot_flat_tree(root=root, color=[feat],
                                        fig_path=out, fig_name=f"{self.analysis_name}_{root}_{feat}.pdf")
        # per-gene
        gene_dir = os.path.join(base, "plot_flat_tree_markers")
        os.makedirs(gene_dir, exist_ok=True)
        for gene in self.adata.var.index:
            self.plot_flat_tree(root=root, color=[gene],
                                fig_path=gene_dir, fig_name=f"{self.analysis_name}_{gene}.pdf")

    # ---------- Main plotting primitives ----------
    # def plot_stream(self, root='S0', color=None, preference=None, dist_scale=0.7,
    #                 factor_num_win=10, factor_min_win=2.0, factor_width=2.5, factor_nrow=200, factor_ncol=400,
    #                 log_scale=False, factor_zoomin=100.0,
    #                 fig_legend_order=None, fig_legend_ncol=1, fig_colorbar_aspect=30,
    #                 vmin=None, vmax=None, fig_path=None, fig_name=None,
    #                 pad=1.08, w_pad=None, h_pad=None):
    #     """
    #     Stream plot with categorical, *_pseudotime (continuous viridis), and numeric (continuous turbo) modes.
    #     - Auto min-max scales numeric VAR features to [0,1] before computing polygons, ensuring 0–1 colorbars.
    #     """
    #     if fig_path is None:
    #         fig_path = self.output_folder
    #     fig_size = self.figsize
    #     color = list(dict.fromkeys(color or ['label']))
    #
    #     # ---- Collect annotations & mark if any numeric VAR is used (to choose colormap turbo) ----
    #     dict_ann = {}
    #     use_turbo = False  # if any feature comes from var_names, we default to turbo for numeric
    #     for ann in color:
    #         if ann in self.adata.obs.columns:
    #             dict_ann[ann] = self.adata.obs[ann]
    #         elif ann in self.adata.var_names:
    #             # Pull expression vector
    #             vec = self.adata.obs_vector(ann)
    #
    #             # ---- AUTO MIN-MAX SCALE for numeric VAR features BEFORE polygon computation ----
    #             # (to guarantee colorbars in [0,1])
    #             # Handle constant vectors safely
    #             vmin0 = np.nanmin(vec)
    #             vmax0 = np.nanmax(vec)
    #             if np.isfinite(vmin0) and np.isfinite(vmax0) and vmax0 > vmin0:
    #                 vec = (vec - vmin0) / (vmax0 - vmin0)
    #             else:
    #                 vec = np.zeros_like(vec, dtype=float)
    #
    #             dict_ann[ann] = pd.Series(vec, index=self.adata.obs_names, name=ann)
    #             use_turbo = True
    #         else:
    #             self.log.error(f"'{ann}' not found in obs or var.")
    #
    #     # ---- Root & preference handling ----
    #     flat_tree = self.adata.uns['flat_tree']
    #     label_to_node = {v: k for k, v in nx.get_node_attributes(flat_tree, 'label').items()}
    #     if root not in label_to_node:
    #         self.log.error(f"There is no root '{root}'")
    #     preference_nodes = [label_to_node[x] for x in preference] if preference else None
    #
    #     # ---- Legend order for categorical features ----
    #     legend_order = {ann: np.unique(dict_ann[ann]) for ann in color if is_string_dtype(dict_ann[ann])}
    #     for ann_ in list(legend_order.keys()):
    #         legend_order[ann_] = sorted(legend_order[ann_], key=lambda x: int(x) if str(x).isdigit() else str(x))
    #     if fig_legend_order:
    #         if not isinstance(fig_legend_order, dict):
    #             self.log.error("`fig_legend_order` must be a dict")
    #         for ann_, order_ in fig_legend_order.items():
    #             if ann_ in legend_order:
    #                 legend_order[ann_] = order_
    #
    #     # ---- Compute polygons for categorical and/or numeric once ----
    #     dict_plot = {}
    #     if any(is_string_dtype(v) for v in dict_ann.values()):
    #         dict_verts_str, dict_extent_str = self.cal_stream_polygon_string(
    #             dict_ann, root=root, preference=preference_nodes,
    #             dist_scale=dist_scale,
    #             factor_num_win=factor_num_win, factor_min_win=factor_min_win,
    #             factor_width=factor_width, log_scale=log_scale, factor_zoomin=factor_zoomin
    #         )
    #         dict_plot['string'] = [dict_verts_str, dict_extent_str]
    #
    #     if any(is_numeric_dtype(v) for v in dict_ann.values()) or any(("_pseudotime" in k) for k in dict_ann.keys()):
    #         verts_num, extent_num, ann_order_num, dict_ann_df_num, dict_im_array_num = self.cal_stream_polygon_numeric(
    #             dict_ann, root=root, preference=preference_nodes, dist_scale=dist_scale,
    #             factor_num_win=factor_num_win, factor_min_win=factor_min_win,
    #             factor_width=factor_width, factor_nrow=factor_nrow, factor_ncol=factor_ncol,
    #             log_scale=log_scale, factor_zoomin=factor_zoomin
    #         )
    #         dict_plot['numeric'] = [verts_num, extent_num, ann_order_num, dict_ann_df_num, dict_im_array_num]
    #
    #     # ---- Plot each requested feature ----
    #     for ann in color:
    #         fig, ax = plt.subplots(figsize=fig_size)
    #
    #         # --- CATEGORICAL: same palette logic as plot_stream_sc ---
    #         if is_string_dtype(dict_ann[ann]):
    #             # Preferred order: categorical categories; else numeric-aware sorted
    #             if pd.api.types.is_categorical_dtype(dict_ann[ann]):
    #                 hue_order = list(dict_ann[ann].cat.categories)
    #             else:
    #                 uniq = np.unique(dict_ann[ann])
    #                 hue_order = sorted(uniq, key=lambda x: int(x) if str(x).isdigit() else str(x))
    #
    #             raw_palette = self.adata.uns.get(f"{ann}_colors", None)
    #             if raw_palette is not None and len(raw_palette) >= len(hue_order):
    #                 palette_map = dict(zip(hue_order, raw_palette[:len(hue_order)]))
    #             else:
    #                 # Fallback to mpl default cycle
    #                 import matplotlib as mpl
    #                 from itertools import cycle
    #                 default_colors = list(mpl.rcParams['axes.prop_cycle'].by_key().get('color', []))
    #                 if not default_colors:
    #                     default_colors = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']
    #                 palette_map = dict(zip(hue_order, (c for c in cycle(default_colors))))
    #
    #             verts = dict_plot['string'][0][ann]
    #             extent = dict_plot['string'][1][ann]
    #             xmin, xmax = extent['xmin'], extent['xmax']
    #             ymin, ymax = extent['ymin'], extent['ymax']
    #             ymin -= (ymax - ymin) * 0.1
    #             ymax += (ymax - ymin) * 0.1
    #
    #             legend_labels = []
    #             for ann_i in hue_order:
    #                 polygon = Polygon(verts[ann_i], closed=True, color=palette_map[ann_i], alpha=0.8, lw=0)
    #                 ax.add_patch(polygon)
    #                 legend_labels.append(str(ann_i))
    #
    #             ax.legend(
    #                 legend_labels, bbox_to_anchor=(1.03, 0.5), loc='center left',
    #                 ncol=fig_legend_ncol, frameon=False, columnspacing=0.4,
    #                 borderaxespad=0.2, handletextpad=0.3
    #             )
    #
    #         # --- SPECIAL CONTINUOUS: *_pseudotime → viridis (assumed already scaled by numeric pipeline) ---
    #         elif "_pseudotime" in ann:
    #             verts, extent, ann_order, dict_ann_df, dict_im_array = dict_plot['numeric']
    #             xmin, xmax = extent['xmin'], extent['xmax']
    #             ymin, ymax = extent['ymin'], extent['ymax']
    #             ymin -= (ymax - ymin) * 0.1
    #             ymax += (ymax - ymin) * 0.1
    #
    #             last_im = None
    #             for ann_i in ann_order:
    #                 last_im = ax.imshow(
    #                     dict_im_array[ann][ann_i], interpolation='bicubic',
    #                     extent=[xmin, xmax, ymin, ymax], aspect='auto', cmap="viridis"
    #                 )
    #                 clip_path = Polygon(verts[ann_i], facecolor='none', edgecolor='none', closed=True)
    #                 ax.add_patch(clip_path)
    #                 last_im.set_clip_path(clip_path)
    #
    #             cbar = plt.colorbar(last_im, ax=ax, pad=0.04, fraction=0.02, aspect=fig_colorbar_aspect)
    #             cbar.solids.set_edgecolor("face")
    #             cbar.set_label(ann, rotation=270, labelpad=12, fontsize=10, fontweight='bold')
    #             ticks = np.linspace(0, 1, 6)
    #             cbar.set_ticks(ticks)
    #             cbar.set_ticklabels([f"{t:.1f}" for t in ticks])
    #             cbar.ax.tick_params(labelsize=8)
    #
    #         # --- NUMERIC CONTINUOUS: turbo if var-driven (use_turbo), labeled colorbar, ticks 0–1 ---
    #         else:
    #             verts, extent, ann_order, dict_ann_df, dict_im_array = dict_plot['numeric']
    #             xmin, xmax = extent['xmin'], extent['xmax']
    #             ymin, ymax = extent['ymin'], extent['ymax']
    #             ymin -= (ymax - ymin) * 0.1
    #             ymax += (ymax - ymin) * 0.1
    #
    #             cmap = 'turbo' if use_turbo else None
    #             last_im = None
    #             for ann_i in ann_order:
    #                 # Since we scaled var features to [0,1], default vmin/vmax are 0/1 unless user overrides
    #                 vmin_i = 0.0 if (vmin is None and ann in self.adata.var_names) else (
    #                     dict_ann_df[ann].loc[ann_i].min() if vmin is None else vmin)
    #                 vmax_i = 1.0 if (vmax is None and ann in self.adata.var_names) else (
    #                     dict_ann_df[ann].loc[ann_i].max() if vmax is None else vmax)
    #                 last_im = ax.imshow(
    #                     dict_im_array[ann][ann_i], interpolation='bicubic',
    #                     extent=[xmin, xmax, ymin, ymax], vmin=vmin_i, vmax=vmax_i,
    #                     aspect='auto', cmap=cmap
    #                 )
    #                 clip_path = Polygon(verts[ann_i], facecolor='none', edgecolor='none', closed=True)
    #                 ax.add_patch(clip_path)
    #                 last_im.set_clip_path(clip_path)
    #
    #             cbar = plt.colorbar(last_im, ax=ax, pad=0.04, fraction=0.02, aspect=fig_colorbar_aspect)
    #             cbar.solids.set_edgecolor("face")
    #             label_txt = f"{ann} scaled expression" if ann in self.adata.var_names else f"{ann}"
    #             cbar.set_label(label_txt, rotation=270, labelpad=12, fontsize=10, fontweight='bold')
    #
    #             # If var feature (auto-scaled), show 0–1 ticks; else derive from range unless user set vmin/vmax
    #             if ann in self.adata.var_names and vmin is None and vmax is None:
    #                 ticks = np.linspace(0, 1, 6)
    #                 cbar.set_ticks(ticks)
    #                 cbar.set_ticklabels([f"{t:.1f}" for t in ticks])
    #             cbar.ax.tick_params(labelsize=8)
    #
    #             if use_turbo:
    #                 ax.set_title(f'{ann} (intensity)', fontsize=12)
    #
    #         # ---- Common axes cosmetics ----
    #         ax.set_xlim(xmin, xmax)
    #         ax.set_ylim(ymin, ymax)
    #         ax.set_xlabel("pseudotime", labelpad=2)
    #         ax.spines['left'].set_visible(False)
    #         ax.spines['right'].set_visible(False)
    #         ax.spines['top'].set_visible(False)
    #         ax.get_yaxis().set_visible(False)
    #         ax.locator_params(axis='x', nbins=8)
    #         ax.tick_params(axis="x", pad=-1)
    #         ax.set_title(f'Root: {root}, Color: {ann}', fontsize=14)
    #
    #         plt.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)
    #         fig_name_use = fig_name or f"{root}_{ann}.pdf"
    #         import os
    #         os.makedirs(fig_path, exist_ok=True)
    #         plt.savefig(os.path.join(fig_path, fig_name_use), pad_inches=1, bbox_inches='tight', dpi=100)
    #         plt.close(fig)

    def plot_flat_tree(
            self,
            root="S0",
            color=None,
            dist_scale=0.4,
            fig_legend_order=None,
            fig_legend_ncol=1,
            fig_ncol=3,
            vmin=None,
            vmax=None,
            fig_path=None,
            fig_name=None,
            pad=1.08,
            w_pad=None,
            h_pad=None,
            alpha=0.8,
            dot_size=15,
    ):
        """
        Flat-tree scatter panels.

        Behavior requested:
          - If ANY categorical panel needs a palette (adata.uns[f"{ann}_colors"]) that is missing
            or incompatible with the number of categories, the function DOES NOT save the figure
            and returns immediately (no plot generated).
          - Robust categorical ordering: avoids str/int sort TypeError by normalizing categories.
          - Scales var-based (continuous) annotations to [0, 1] using MinMaxScaler.
        """
        # ----------------------------
        # paths / inputs
        # ----------------------------
        if fig_path is None:
            fig_path = self.output_folder
        os.makedirs(fig_path, exist_ok=True)

        fig_size = self.figsize
        color = list(dict.fromkeys(color or ["label"]))  # unique, preserve order

        # ----------------------------
        # collect annotations
        # ----------------------------
        dict_ann = {}
        var_anns = []
        for ann in color:
            if ann in self.adata.obs.columns:
                dict_ann[ann] = self.adata.obs[ann]
            elif ann in self.adata.var_names:
                dict_ann[ann] = self.adata.obs_vector(ann)
                var_anns.append(ann)
            else:
                self.log.error(f"'{ann}' not found in obs or var.")

        # Nothing valid -> do nothing
        valid_color = [ann for ann in color if ann in dict_ann]
        if not valid_color:
            # self.log.warning("No valid entries in `color`. Skipping plot_flat_tree().")
            return

        # ----------------------------
        # positions / tree
        # ----------------------------
        self.add_flat_tree_node_pos()
        flat_tree = self.adata.uns["flat_tree"]
        self.add_flat_tree_cell_pos(dist_scale)

        ft_node_pos = nx.get_node_attributes(flat_tree, "pos_spring")
        ft_node_label = nx.get_node_attributes(flat_tree, "label")

        # ----------------------------
        # build plotting dataframe
        # ----------------------------
        df_plot = pd.DataFrame(
            index=self.adata.obs.index,
            data=self.adata.obsm["X_spring"],
            columns=["FlatTree1", "FlatTree2"],
        )
        for ann in valid_color:
            df_plot[ann] = dict_ann[ann]

        df_plot_shuf = df_plot.sample(frac=1, random_state=100).copy()
        point_size = max(1.0, min(dot_size, 60000.0 / max(len(df_plot_shuf), 1)))

        # scale ONLY var-based annotations to [0,1]
        if var_anns:
            scaler = MinMaxScaler()
            for ann in var_anns:
                if ann in df_plot_shuf.columns:
                    try:
                        df_plot_shuf[ann] = scaler.fit_transform(df_plot_shuf[[ann]])
                    except Exception:
                        # keep original if scaling fails
                        pass

        # prefer turbo for continuous panels if any var annotation is present
        use_turbo = len(var_anns) > 0

        # ----------------------------
        # helpers
        # ----------------------------
        def _safe_sorted_unique(series: pd.Series):
            """
            Return safe ordered unique values as STRINGS (prevents str/int comparisons).
            If all values are digit-like, sort numerically.
            """
            vals = pd.unique(series.dropna())
            vals_str = [str(v) for v in vals]
            if not vals_str:
                return []
            if all(v.isdigit() for v in vals_str):
                return sorted(vals_str, key=lambda x: int(x))
            return sorted(vals_str)

        # build legend order for categorical (string dtype) annotations
        legend_order = {
            ann: _safe_sorted_unique(df_plot_shuf[ann])
            for ann in valid_color
            if ann in df_plot_shuf.columns and is_string_dtype(df_plot_shuf[ann])
        }

        # apply user overrides
        if fig_legend_order:
            if not isinstance(fig_legend_order, dict):
                self.log.error("`fig_legend_order` must be a dict")
            else:
                for ann, order in fig_legend_order.items():
                    if ann in legend_order and order is not None:
                        legend_order[ann] = [str(x) for x in order]

        # ----------------------------
        # PRECHECK: if any categorical panel requires a palette that is missing / invalid -> skip whole figure
        # ----------------------------
        for ann in valid_color:
            if ann in df_plot_shuf.columns and is_string_dtype(df_plot_shuf[ann]):
                palette_key = f"{ann}_colors"
                if palette_key not in self.adata.uns:
                    # requested: do not generate plot at all
                    # self.log.warning(f"Skipping plot_flat_tree: missing adata.uns['{palette_key}']")
                    return

                # normalize categories to strings and determine order
                cats = _safe_sorted_unique(df_plot_shuf[ann].astype(str))
                pal = self.adata.uns.get(palette_key, None)
                if pal is None or len(pal) < len(cats):
                    # requested: do not generate plot at all
                    # self.log.warning(f"Skipping plot_flat_tree: palette '{palette_key}' incompatible.")
                    return

        # ----------------------------
        # figure layout
        # ----------------------------
        fig_ncol_use = min(fig_ncol, len(valid_color))
        fig_nrow_use = int(np.ceil(len(valid_color) / fig_ncol_use))
        fig = plt.figure(figsize=(fig_size[0] * fig_ncol_use * 1.05, fig_size[1] * fig_nrow_use))

        # ----------------------------
        # plotting
        # ----------------------------
        for i, ann in enumerate(valid_color):
            ax_i = fig.add_subplot(fig_nrow_use, fig_ncol_use, i + 1)

            # categorical
            if ann in df_plot_shuf.columns and is_string_dtype(df_plot_shuf[ann]):
                df_plot_shuf[ann] = df_plot_shuf[ann].astype(str)
                unique_vals = legend_order.get(ann, _safe_sorted_unique(df_plot_shuf[ann]))

                palette_key = f"{ann}_colors"
                pal = self.adata.uns[palette_key]  # safe due to precheck

                collection_start = len(ax_i.collections)
                sns.scatterplot(
                    ax=ax_i,
                    x="FlatTree1",
                    y="FlatTree2",
                    hue=ann,
                    hue_order=unique_vals,
                    data=df_plot_shuf,
                    alpha=alpha,
                    linewidth=0,
                    s=point_size,
                    palette=pal,
                )
                for collection in ax_i.collections[collection_start:]:
                    collection.set_rasterized(True)
                handles, labels = ax_i.get_legend_handles_labels()
                ax_i.legend(
                    handles=handles,
                    labels=labels,
                    bbox_to_anchor=(1, 0.5),
                    loc="center left",
                    ncol=fig_legend_ncol,
                    frameon=False,
                )

            # pseudotime-like continuous
            elif "_pseudotime" in str(ann):
                sc_i = ax_i.scatter(
                    df_plot_shuf["FlatTree1"],
                    df_plot_shuf["FlatTree2"],
                    c=df_plot_shuf[ann],
                    cmap="viridis",
                    alpha=alpha,
                    s=point_size,
                    linewidths=0,
                    rasterized=True,
                )
                cbar = plt.colorbar(sc_i, ax=ax_i, pad=0.02, fraction=0.05, aspect=40)
                cbar.solids.set_edgecolor("face")
                cbar.set_label(ann, rotation=270, labelpad=12, fontsize=10, fontweight="bold")

            # other continuous
            else:
                try:
                    vmin_i = df_plot_shuf[ann].min() if vmin is None else vmin
                    vmax_i = df_plot_shuf[ann].max() if vmax is None else vmax
                except Exception:
                    vmin_i, vmax_i = None, None

                cmap = "turbo" if use_turbo else None
                sc_i = ax_i.scatter(
                    df_plot_shuf["FlatTree1"],
                    df_plot_shuf["FlatTree2"],
                    c=df_plot_shuf[ann],
                    vmin=vmin_i,
                    vmax=vmax_i,
                    alpha=alpha,
                    cmap=cmap,
                    s=point_size,
                    linewidths=0,
                    rasterized=True,
                )
                cbar = plt.colorbar(sc_i, ax=ax_i, pad=0.02, fraction=0.05, aspect=40)
                cbar.solids.set_edgecolor("face")
                cbar.set_label(
                    f"{ann} scaled expression",
                    rotation=270,
                    labelpad=12,
                    fontsize=10,
                    fontweight="bold",
                )
                # nice ticks for [0,1] scaled
                try:
                    ticks = np.linspace(0, 1, 6)
                    cbar.set_ticks(ticks)
                    cbar.set_ticklabels([f"{t:.1f}" for t in ticks])
                except Exception:
                    pass
                cbar.ax.tick_params(labelsize=8)

            # overlay tree edges
            for edge_i in flat_tree.edges():
                try:
                    branch_i_pos = np.array([ft_node_pos[n] for n in edge_i])
                    ax_i.plot(branch_i_pos[:, 0], branch_i_pos[:, 1], c="#263238", alpha=0.9,
                              linewidth=1.5, zorder=4)
                except Exception:
                    continue

            # overlay node labels
            for node_i in flat_tree.nodes():
                try:
                    ax_i.text(
                        ft_node_pos[node_i][0],
                        ft_node_pos[node_i][1],
                        ft_node_label.get(node_i, str(node_i)),
                        color="black",
                        fontsize=1 * plt.rcParams["font.size"],
                        fontweight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.2},
                        ha="left",
                        va="bottom",
                        zorder=5,
                    )
                except Exception:
                    continue

            ax_i.locator_params(axis="x", nbins=5)
            ax_i.locator_params(axis="y", nbins=5)
            ax_i.tick_params(axis="x", pad=3, labelsize=9)
            ax_i.tick_params(axis="y", pad=3, labelsize=9)
            ax_i.set_title(f"Color: {ann}", fontsize=13, fontweight="bold")
            ax_i.set_aspect("equal", adjustable="datalim")

        # ----------------------------
        # save
        # ----------------------------
        plt.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)
        fig_name_use = fig_name or f"{self.analysis_name}_{root}_{valid_color[0]}.pdf"
        plt.savefig(os.path.join(fig_path, fig_name_use), pad_inches=0.15, bbox_inches="tight", dpi=300)
        plt.close(fig)

    def plot_stream_sc_all(self):
        plot_stream_folder = os.path.join(self.Trajectory_folder, "Plot_stream_sc")
        os.makedirs(plot_stream_folder, exist_ok=True)
        all_roots = list(set(nx.get_node_attributes(self.adata.uns['flat_tree'], 'label').values()))
        self.adata.obs['pheno_leiden'] = self.adata.obs['pheno_leiden'].astype(str)
        for root in all_roots:
            out = os.path.join(plot_stream_folder, root)
            os.makedirs(out, exist_ok=True)
            self.plot_stream_sc(root=root, color=['pheno_leiden'],
                                fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_{self.typeclustering}.pdf")
            self.plot_stream_sc(root=root, color=[f'S{root[-1]}_pseudotime'],
                                fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_pseudotime.pdf")
            for feat in ['Cell_type', 'EXP', 'ID', 'Time_point', 'Condition', 'Count']:
                if feat in self.adata.obs and self.adata.obs[feat].nunique() > 1:
                    self.plot_stream_sc(root=root, color=[feat],
                                        fig_path=out, fig_name=f"{self.analysis_name}_{root}_{feat}.pdf")
            for gene in self.adata.var.index:
                self.plot_stream_sc(root=root, color=[gene],
                                    fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_{gene}.pdf")

    def plot_stream_sc(
            self,
            root="S0",
            color=None,
            dist_scale=0.4,
            dist_pctl=95,
            fig_legend_ncol=1,
            fig_legend_order=None,
            vmin=None,
            vmax=None,
            alpha=0.8,
            dot_size=20,
            fig_name=None,
            pad=1.08,
            w_pad=None,
            h_pad=None,
            fig_path=None,
    ):
        """
        Stream scatter (one figure per `ann`).

        Requested behavior:
          - If `ann` is categorical (string dtype) and adata.uns[f"{ann}_colors"] is missing
            OR has insufficient colors, DO NOT generate/save that plot (skip that `ann`).
          - Robust ordering for categorical values (avoids str/int sorting crash).
          - Scales var-based annotations to [0,1] (MinMax) when `ann` is in adata.var.
        """
        if fig_path is None:
            fig_path = self.output_folder
        os.makedirs(fig_path, exist_ok=True)

        fig_size = self.figsize
        color = list(dict.fromkeys(color or []))  # unique preserve order

        # ----------------------------
        # collect annotations
        # ----------------------------
        dict_ann = {}
        var_anns = []
        for ann in color:
            if ann in self.adata.obs.columns:
                dict_ann[ann] = self.adata.obs[ann]
            elif ann in self.adata.var_names:
                dict_ann[ann] = self.adata.obs_vector(ann)
                var_anns.append(ann)
            else:
                self.log.error(f"'{ann}' not found in obs or var.")

        valid_color = [ann for ann in color if ann in dict_ann]
        if not valid_color:
            # self.log.warning("No valid entries in `color`. Skipping plot_stream_sc().")
            return

        # ----------------------------
        # tree / stream positions
        # ----------------------------
        flat_tree = self.adata.uns["flat_tree"]
        ft_node_label = nx.get_node_attributes(flat_tree, "label")
        label_to_node = {v: k for k, v in ft_node_label.items()}
        if root not in label_to_node:
            self.log.error(f"There is no root '{root}'")
            return

        self.add_stream_sc_pos(root=root, dist_scale=dist_scale, dist_pctl=dist_pctl)
        stream_key = "stream_" + root
        stream_nodes = self.adata.uns[stream_key]["nodes"]
        stream_edges = self.adata.uns[stream_key]["edges"]

        # ----------------------------
        # build plotting dataframe
        # ----------------------------
        df_plot = pd.DataFrame(
            index=self.adata.obs.index,
            data=self.adata.obsm["X_stream_" + root],
            columns=["pseudotime", "dist"],
        )
        for ann in valid_color:
            df_plot[ann] = dict_ann[ann]

        df_plot_shuf = df_plot.sample(frac=1, random_state=100).copy()
        point_size = max(1.0, min(dot_size, 60000.0 / max(len(df_plot_shuf), 1)))

        # scale ONLY var-based annotations to [0,1]
        if var_anns:
            scaler = MinMaxScaler()
            for ann in var_anns:
                if ann in df_plot_shuf.columns:
                    try:
                        df_plot_shuf[ann] = scaler.fit_transform(df_plot_shuf[[ann]])
                        df_plot[ann] = scaler.fit_transform(df_plot[[ann]])
                    except Exception:
                        pass

        # ----------------------------
        # helpers
        # ----------------------------
        def _safe_sorted_unique(series: pd.Series):
            """Return safe ordered unique values as STRINGS (prevents str/int comparison errors)."""
            vals = pd.unique(series.dropna())
            vals_str = [str(v) for v in vals]
            if not vals_str:
                return []
            if all(v.isdigit() for v in vals_str):
                return sorted(vals_str, key=lambda x: int(x))
            return sorted(vals_str)

        # legend order (optional; mainly used if you want to override)
        legend_order = {
            ann: _safe_sorted_unique(df_plot_shuf[ann])
            for ann in valid_color
            if ann in df_plot_shuf.columns and is_string_dtype(df_plot_shuf[ann])
        }
        if fig_legend_order:
            if not isinstance(fig_legend_order, dict):
                self.log.error("`fig_legend_order` must be a dictionary")
            else:
                for ann, order in fig_legend_order.items():
                    if ann in legend_order and order is not None:
                        legend_order[ann] = [str(x) for x in order]

        # ----------------------------
        # one plot per annotation
        # ----------------------------
        for ann in valid_color:
            fig = plt.figure(figsize=fig_size)
            ax_i = fig.add_subplot(1, 1, 1)

            # ============================
            # categorical
            # ============================
            if is_string_dtype(df_plot_shuf[ann]):
                # normalize to strings (prevents mixed int/str issues)
                df_plot_shuf[ann] = df_plot_shuf[ann].astype(str)
                df_plot[ann] = df_plot[ann].astype(str)

                unique_vals = legend_order.get(ann, _safe_sorted_unique(df_plot_shuf[ann]))

                palette_key = f"{ann}_colors"
                if palette_key not in self.adata.uns:
                    plt.close(fig)
                    continue

                pal = self.adata.uns.get(palette_key, None)
                if pal is None or len(pal) < len(unique_vals):
                    plt.close(fig)
                    continue

                collection_start = len(ax_i.collections)
                sns.scatterplot(
                    ax=ax_i,
                    x="pseudotime",
                    y="dist",
                    hue=ann,
                    hue_order=unique_vals,
                    data=df_plot_shuf,
                    alpha=alpha,
                    linewidth=0,
                    s=point_size,
                    palette=pal,
                )
                for collection in ax_i.collections[collection_start:]:
                    collection.set_rasterized(True)
                handles, labels = ax_i.get_legend_handles_labels()
                ax_i.legend(
                    handles=handles,
                    labels=labels,
                    bbox_to_anchor=(1, 0.5),
                    loc="center left",
                    ncol=fig_legend_ncol,
                    frameon=False,
                )

            # ============================
            # pseudotime-like continuous
            # ============================
            elif "_pseudotime" in str(ann):
                sc_i = ax_i.scatter(
                    df_plot_shuf["pseudotime"],
                    df_plot_shuf["dist"],
                    c=df_plot_shuf[ann],
                    cmap="viridis",
                    alpha=alpha,
                    s=point_size,
                    linewidths=0,
                    rasterized=True,
                )
                cbar = plt.colorbar(sc_i, ax=ax_i, pad=0.02, fraction=0.05, aspect=40)
                cbar.solids.set_edgecolor("face")
                cbar.set_label(ann, rotation=270, labelpad=12, fontsize=10, fontweight="bold")

            # ============================
            # other continuous
            # ============================
            else:
                vmin_i = df_plot[ann].min() if vmin is None else vmin
                vmax_i = df_plot[ann].max() if vmax is None else vmax

                sc_i = ax_i.scatter(
                    df_plot_shuf["pseudotime"],
                    df_plot_shuf["dist"],
                    c=df_plot_shuf[ann],
                    vmin=vmin_i,
                    vmax=vmax_i,
                    cmap="turbo",
                    alpha=alpha,
                    s=point_size,
                    linewidths=0,
                    rasterized=True,
                )
                cbar = plt.colorbar(sc_i, ax=ax_i, pad=0.02, fraction=0.05, aspect=40)
                cbar.solids.set_edgecolor("face")
                cbar.set_label(
                    f"{ann} scaled expression",
                    rotation=270,
                    labelpad=12,
                    fontsize=10,
                    fontweight="bold",
                )
                ticks = np.linspace(0, 1, 6)
                cbar.set_ticks(ticks)
                cbar.set_ticklabels([f"{t:.1f}" for t in ticks])
                cbar.ax.tick_params(labelsize=8)

            # ============================
            # overlay stream edges
            # ============================
            for edge_i in stream_edges.keys():
                branch_i_pos = stream_edges[edge_i]
                bi = pd.DataFrame(branch_i_pos, columns=range(branch_i_pos.shape[1]))
                for ii in np.arange(start=0, stop=bi.shape[0], step=2):
                    if bi.iloc[ii, 0] == bi.iloc[ii + 1, 0]:
                        ax_i.plot(
                            bi.iloc[[ii, ii + 1], 0],
                            bi.iloc[[ii, ii + 1], 1],
                            c="#767070",
                            alpha=0.8,
                            linewidth=1.4,
                            zorder=4,
                        )
                    else:
                        ax_i.plot(
                            bi.iloc[[ii, ii + 1], 0],
                            bi.iloc[[ii, ii + 1], 1],
                            c="black",
                            alpha=1,
                            linewidth=1.5,
                            zorder=4,
                        )

            # overlay node labels
            for node_i in flat_tree.nodes():
                try:
                    ax_i.text(
                        stream_nodes[node_i][0],
                        stream_nodes[node_i][1],
                        ft_node_label[node_i],
                        color="black",
                        fontsize=9,
                        fontweight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.2},
                        ha="left",
                        va="bottom",
                        zorder=5,
                    )
                except Exception:
                    continue

            # style
            ax_i.set_xlabel("Pseudotime", labelpad=5)
            ax_i.spines["left"].set_visible(False)
            ax_i.spines["right"].set_visible(False)
            ax_i.spines["top"].set_visible(False)
            ax_i.get_yaxis().set_visible(False)
            ax_i.locator_params(axis="x", nbins=8)
            ax_i.tick_params(axis="x", pad=3, labelsize=9)
            ax_i.set_title(ann, fontsize=13, fontweight="bold")
            plt.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)

            # save
            fn = fig_name or f"{root}_{ann}.pdf"
            plt.savefig(os.path.join(fig_path, fn), pad_inches=0.15, bbox_inches="tight", dpi=300)
            plt.close(fig)

# plot_stream_sc --> plot_stream_sc_all
