# cytophenograph/trajectory/viz.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import networkx as nx
from pandas.api.types import is_string_dtype, is_numeric_dtype
from cytophenograph.visualization.palettes import build_palette_mapping

from .base import TrajectoryBase  # for type clarity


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
            raise ValueError("n_components should be 2 or 3")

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
    def plot_stream_all(self):
        plot_stream_folder = os.path.join(self.Trajectory_folder, "plot_stream")
        os.makedirs(plot_stream_folder, exist_ok=True)
        all_roots = list(set(nx.get_node_attributes(self.adata.uns['flat_tree'], 'label').values()))
        for root in all_roots:
            out = os.path.join(plot_stream_folder, root)
            os.makedirs(out, exist_ok=True)
            self.adata.obs['pheno_leiden'] = self.adata.obs['pheno_leiden'].astype(int).astype(str)
            pheno_order = sorted(self.adata.obs['pheno_leiden'].unique(), key=int)
            self.adata.obs['pheno_leiden'] = pd.Categorical(self.adata.obs['pheno_leiden'], categories=pheno_order, ordered=True)

            self.plot_stream(root=root, color=['pheno_leiden'],
                             fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_{self.typeclustering}.pdf")
            self.plot_stream(root=root, color=[f'S{root[-1]}_pseudotime'],
                             fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_pseudotime.pdf")
            for feat in self.feattoplot:
                if feat == "cluster": continue
                if feat in self.adata.obs and self.adata.obs[feat].nunique() > 1:
                    self.plot_stream(root=root, color=[feat],
                                     fig_path=out, fig_name=f"{self.analysis_name}_{root}_{feat}.pdf")
            for gene in self.adata.var.index:
                self.plot_stream(root=root, color=[gene],
                                 fig_path=out, fig_name=f"{self.analysis_name}_S{root[-1]}_{gene}.pdf")

    def plot_flat_tree_all(self):
        base = os.path.join(self.Trajectory_folder, "plot_flat_tree")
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
    def plot_stream(self, root='S0', color=None, preference=None, dist_scale=0.7,
                    factor_num_win=10, factor_min_win=2.0, factor_width=2.5, factor_nrow=200, factor_ncol=400,
                    log_scale=False, factor_zoomin=100.0,
                    fig_legend_order=None, fig_legend_ncol=1, fig_colorbar_aspect=30,
                    vmin=None, vmax=None, fig_path=None, fig_name=None,
                    pad=1.08, w_pad=None, h_pad=None):
        if fig_path is None: fig_path = self.output_folder
        fig_size = self.figsize
        color = list(dict.fromkeys(color or ['label']))

        dict_ann = {}; use_turbo = False
        for ann in color:
            if ann in self.adata.obs.columns:
                dict_ann[ann] = self.adata.obs[ann]
            elif ann in self.adata.var_names:
                dict_ann[ann] = self.adata.obs_vector(ann); use_turbo = True
            else:
                raise ValueError(f"'{ann}' not found in obs or var.")

        flat_tree = self.adata.uns['flat_tree']
        label_to_node = {v: k for k, v in nx.get_node_attributes(flat_tree, 'label').items()}
        if root not in label_to_node: raise ValueError(f"There is no root '{root}'")
        preference_nodes = [label_to_node[x] for x in preference] if preference else None

        legend_order = {ann: np.unique(dict_ann[ann]) for ann in color if is_string_dtype(dict_ann[ann])}
        for ann in legend_order:
            legend_order[ann] = sorted(legend_order[ann], key=lambda x: int(x) if str(x).isdigit() else str(x))

        dict_plot = {}
        if any(is_string_dtype(v) for v in dict_ann.values()):
            dict_verts, dict_extent = self.cal_stream_polygon_string(dict_ann, root=root, preference=preference_nodes,
                                                                     dist_scale=dist_scale,
                                                                     factor_num_win=factor_num_win,
                                                                     factor_min_win=factor_min_win,
                                                                     factor_width=factor_width,
                                                                     log_scale=log_scale, factor_zoomin=factor_zoomin)
            dict_plot['string'] = [dict_verts, dict_extent]
        if any(is_numeric_dtype(v) for v in dict_ann.values()):
            verts, extent, ann_order, dict_ann_df, dict_im_array = self.cal_stream_polygon_numeric(
                dict_ann, root=root, preference=preference_nodes, dist_scale=dist_scale,
                factor_num_win=factor_num_win, factor_min_win=factor_min_win, factor_width=factor_width,
                factor_nrow=factor_nrow, factor_ncol=factor_ncol, log_scale=log_scale, factor_zoomin=factor_zoomin)
            dict_plot['numeric'] = [verts, extent, ann_order, dict_ann_df, dict_im_array]

        for ann in color:
            fig, ax = plt.subplots(figsize=fig_size)
            if is_string_dtype(dict_ann[ann]):
                unique_vals = legend_order[ann]
                color_mapping = build_palette_mapping(unique_vals)
                verts = dict_plot['string'][0][ann]; extent = dict_plot['string'][1][ann]
                xmin, xmax, ymin, ymax = extent['xmin'], extent['xmax'], extent['ymin'], extent['ymax']
                ymin -= (ymax - ymin) * 0.1; ymax += (ymax - ymin) * 0.1
                legend_labels = []
                for ann_i in unique_vals:
                    ann_i_str = str(ann_i)
                    polygon = Polygon(verts[ann_i], closed=True, color=color_mapping.get(ann_i_str, 'gray'),
                                      alpha=0.8, lw=0)
                    ax.add_patch(polygon); legend_labels.append(ann_i_str)
                ax.legend(legend_labels, bbox_to_anchor=(1.03, 0.5), loc='center left',
                          ncol=fig_legend_ncol, frameon=False, columnspacing=0.4, borderaxespad=0.2, handletextpad=0.3)
            else:
                verts, extent, ann_order, dict_ann_df, dict_im_array = dict_plot['numeric']
                xmin, xmax, ymin, ymax = extent['xmin'], extent['xmax'], extent['ymin'], extent['ymax']
                ymin -= (ymax - ymin) * 0.1; ymax += (ymax - ymin) * 0.1
                cmap = 'turbo' if use_turbo else None
                for ann_i in ann_order:
                    vmin_i = dict_ann_df[ann].loc[ann_i].min() if vmin is None else vmin
                    vmax_i = dict_ann_df[ann].loc[ann_i].max() if vmax is None else vmax
                    im = ax.imshow(dict_im_array[ann][ann_i], interpolation='bicubic', extent=[xmin, xmax, ymin, ymax],
                                   vmin=vmin_i, vmax=vmax_i, aspect='auto', cmap=cmap)
                    clip_path = Polygon(verts[ann_i], facecolor='none', edgecolor='none', closed=True)
                    ax.add_patch(clip_path); im.set_clip_path(clip_path)
                    plt.colorbar(im, ax=ax, pad=0.04, fraction=0.02, aspect=fig_colorbar_aspect)
                if use_turbo: ax.set_title(f'{ann} (intensity)', fontsize=12)

            ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
            ax.set_xlabel("pseudotime", labelpad=2)
            ax.spines['left'].set_visible(False); ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
            ax.get_yaxis().set_visible(False); ax.locator_params(axis='x', nbins=8); ax.tick_params(axis="x", pad=-1)
            ax.set_title(f'Root: {root}, Color: {ann}', fontsize=14)
            plt.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)
            fig_name_use = fig_name or f"{root}_{ann}.pdf"
            os.makedirs(fig_path, exist_ok=True)
            plt.savefig(os.path.join(fig_path, fig_name_use), pad_inches=1, bbox_inches='tight', dpi=100)
            plt.close(fig)

    def plot_flat_tree(self, root='S0', color=None, dist_scale=0.4,
                       fig_legend_order=None, fig_legend_ncol=1, fig_ncol=3,
                       vmin=None, vmax=None, fig_path=None, fig_name=None,
                       pad=1.08, w_pad=None, h_pad=None,
                       alpha=0.8, dot_size=15):
        import numpy as np
        if fig_path is None: fig_path = self.output_folder
        fig_size = self.figsize
        color = list(dict.fromkeys(color or ['label']))

        dict_ann = {}; use_turbo = False
        for ann in color:
            if ann in self.adata.obs.columns: dict_ann[ann] = self.adata.obs[ann]
            elif ann in self.adata.var_names: dict_ann[ann] = self.adata.obs_vector(ann); use_turbo = True
            else: raise ValueError(f"'{ann}' not found in obs or var.")

        self.add_flat_tree_node_pos()
        flat_tree = self.adata.uns['flat_tree']
        self.add_flat_tree_cell_pos(dist_scale)

        ft_node_pos = nx.get_node_attributes(flat_tree, 'pos_spring')
        ft_node_label = nx.get_node_attributes(flat_tree, 'label')
        df_plot = pd.DataFrame(index=self.adata.obs.index, data=self.adata.obsm['X_spring'], columns=['FlatTree1', 'FlatTree2'])
        for ann in color: df_plot[ann] = dict_ann[ann]
        df_plot_shuf = df_plot.sample(frac=1, random_state=100)

        legend_order = {ann: sorted(np.unique(df_plot_shuf[ann]), key=lambda x: int(x) if str(x).isdigit() else str(x))
                        for ann in color if is_string_dtype(df_plot_shuf[ann])}
        if fig_legend_order:
            if not isinstance(fig_legend_order, dict): raise TypeError("`fig_legend_order` must be a dict")
            for ann in fig_legend_order:
                if ann in legend_order: legend_order[ann] = fig_legend_order[ann]

        fig_ncol = min(fig_ncol, len(color)); fig_nrow = int(np.ceil(len(color) / fig_ncol))
        fig = plt.figure(figsize=(fig_size[0] * fig_ncol * 1.05, fig_size[1] * fig_nrow))

        for i, ann in enumerate(color):
            ax_i = fig.add_subplot(fig_nrow, fig_ncol, i + 1)
            if is_string_dtype(df_plot[ann]):
                color_mapping = build_palette_mapping(unique_vals)
                sc_i = sns.scatterplot(ax=ax_i, x='FlatTree1', y='FlatTree2',
                                       hue=ann, hue_order=unique_vals,
                                       data=df_plot_shuf, alpha=alpha, linewidth=0,
                                       palette=color_mapping, s=dot_size)
                handles, labels = ax_i.get_legend_handles_labels()
                ax_i.legend(handles=handles, labels=labels, bbox_to_anchor=(1, 0.5), loc='center left',
                            ncol=fig_legend_ncol, frameon=False)
            else:
                vmin_i = df_plot[ann].min() if vmin is None else vmin
                vmax_i = df_plot[ann].max() if vmax is None else vmax
                cmap = 'turbo' if use_turbo else None
                sc_i = ax_i.scatter(df_plot_shuf['FlatTree1'], df_plot_shuf['FlatTree2'],
                                    c=df_plot_shuf[ann], vmin=vmin_i, vmax=vmax_i,
                                    alpha=alpha, cmap=cmap, s=dot_size)
                cbar = plt.colorbar(sc_i, ax=ax_i, pad=0.01, fraction=0.05, aspect=40)
                cbar.solids.set_edgecolor("face"); cbar.ax.locator_params(nbins=5)

            for edge_i in flat_tree.edges():
                branch_i_pos = np.array([ft_node_pos[i] for i in edge_i])
                ax_i.plot(branch_i_pos[:, 0], branch_i_pos[:, 1], c='black', alpha=0.8)

            for node_i in flat_tree.nodes():
                ax_i.text(ft_node_pos[node_i][0], ft_node_pos[node_i][1], ft_node_label[node_i],
                          color='black', fontsize=1 * plt.rcParams['font.size'], ha='left', va='bottom')

            ax_i.set_xlabel("FlatTree1", labelpad=2); ax_i.set_ylabel("FlatTree2", labelpad=0)
            ax_i.locator_params(axis='x', nbins=5); ax_i.locator_params(axis='y', nbins=5)
            ax_i.tick_params(axis="x", pad=-1); ax_i.tick_params(axis="y", pad=-3)
            ax_i.set_title(f'Root: {root}, Color: {ann}', fontsize=14)

        plt.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)
        fig_name_use = fig_name or f"{self.analysis_name}_{root}_{color[0]}.pdf"
        plt.savefig(os.path.join(fig_path, fig_name_use), pad_inches=1, bbox_inches='tight', dpi=100)
        plt.close(fig)

    def plot_stream_sc_all(self):
        plot_stream_folder = os.path.join(self.Trajectory_folder, "plot_stream_sc")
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

    def plot_stream_sc(self, root='S0', color=None, dist_scale=0.4, dist_pctl=95,
                       fig_legend_ncol=1, fig_legend_order=None,
                       vmin=None, vmax=None, alpha=0.8, dot_size=20, fig_name=None,
                       pad=1.08, w_pad=None, h_pad=None, fig_path=None):
        if fig_path is None: fig_path = self.output_folder
        fig_size = self.figsize
        color = list(dict.fromkeys(color or []))
        dict_ann = {}
        for ann in color:
            if ann in self.adata.obs.columns: dict_ann[ann] = self.adata.obs[ann]
            elif ann in self.adata.var_names: dict_ann[ann] = self.adata.obs_vector(ann)
            else: raise ValueError(f"'{ann}' not found in obs or var.")

        flat_tree = self.adata.uns['flat_tree']
        ft_node_label = nx.get_node_attributes(flat_tree, 'label')
        label_to_node = {v: k for k, v in ft_node_label.items()}
        if root not in label_to_node: raise ValueError(f"There is no root '{root}'")

        self.add_stream_sc_pos(root=root, dist_scale=dist_scale, dist_pctl=dist_pctl)
        stream_nodes = self.adata.uns['stream_' + root]['nodes']
        stream_edges = self.adata.uns['stream_' + root]['edges']
        df_plot = pd.DataFrame(index=self.adata.obs.index, data=self.adata.obsm['X_stream_' + root],
                               columns=['pseudotime', 'dist'])
        for ann in color: df_plot[ann] = dict_ann[ann]
        df_plot_shuf = df_plot.sample(frac=1, random_state=100)

        legend_order = {ann: np.unique(df_plot_shuf[ann]) for ann in color if is_string_dtype(df_plot_shuf[ann])}
        if fig_legend_order:
            if not isinstance(fig_legend_order, dict): raise TypeError("`fig_legend_order` must be a dictionary")
            for ann in fig_legend_order:
                if ann in legend_order: legend_order[ann] = fig_legend_order[ann]

        for ann in color:
            fig = plt.figure(figsize=fig_size); ax_i = fig.add_subplot(1, 1, 1)
            if is_string_dtype(df_plot[ann]):
                unique_vals = np.unique(df_plot[ann])
                if all(str(v).isdigit() for v in unique_vals):
                    unique_vals = sorted(unique_vals, key=lambda x: int(x))
                else:
                    unique_vals = sorted(unique_vals)
                palette = color_palette("husl", len(unique_vals))
                sc_i = sns.scatterplot(ax=ax_i, x='pseudotime', y='dist', hue=ann, hue_order=unique_vals,
                                       data=df_plot_shuf, alpha=alpha, linewidth=0, s=dot_size, palette=palette)
                handles, labels = ax_i.get_legend_handles_labels()
                ax_i.legend(handles=handles, labels=labels, bbox_to_anchor=(1, 0.5),
                            loc='center left', ncol=fig_legend_ncol, frameon=False)
            else:
                vmin_i = df_plot[ann].min() if vmin is None else vmin
                vmax_i = df_plot[ann].max() if vmax is None else vmax
                sc_i = ax_i.scatter(df_plot_shuf['pseudotime'], df_plot_shuf['dist'],
                                    c=df_plot_shuf[ann], vmin=vmin_i, vmax=vmax_i, alpha=alpha, s=dot_size)
                cbar = plt.colorbar(sc_i, ax=ax_i, pad=0.01, fraction=0.05, aspect=40)
                cbar.solids.set_edgecolor("face"); cbar.ax.locator_params(nbins=5)

            for edge_i in stream_edges.keys():
                branch_i_pos = stream_edges[edge_i]
                bi = pd.DataFrame(branch_i_pos, columns=range(branch_i_pos.shape[1]))
                for ii in np.arange(start=0, stop=bi.shape[0], step=2):
                    if bi.iloc[ii, 0] == bi.iloc[ii + 1, 0]:
                        ax_i.plot(bi.iloc[[ii, ii + 1], 0], bi.iloc[[ii, ii + 1], 1], c='#767070', alpha=0.8)
                    else:
                        ax_i.plot(bi.iloc[[ii, ii + 1], 0], bi.iloc[[ii, ii + 1], 1], c='black', alpha=1)

            for node_i in flat_tree.nodes():
                ax_i.text(stream_nodes[node_i][0], stream_nodes[node_i][1], ft_node_label[node_i],
                          color='black', fontsize=0.9 * plt.rcParams['font.size'], ha='left', va='bottom')

            ax_i.set_xlabel("pseudotime", labelpad=2)
            ax_i.spines['left'].set_visible(False); ax_i.spines['right'].set_visible(False); ax_i.spines['top'].set_visible(False)
            ax_i.get_yaxis().set_visible(False); ax_i.locator_params(axis='x', nbins=8); ax_i.tick_params(axis="x", pad=-1)
            ax_i.set_title(ann); plt.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)

            fn = fig_name or f"{root}_{ann}.pdf"
            os.makedirs(fig_path, exist_ok=True)
            plt.savefig(os.path.join(fig_path, fn), pad_inches=1, bbox_inches='tight', dpi=100)
            plt.close(fig)
