"""Explainability helpers for clustering."""
import os
import traceback
import numpy as np
import seaborn as sns
import shap
import fasttreeshap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


class ClusteringExplainabilityMixin:
    """Provides SHAP explainability routines."""

    def subset_adata_by_cluster(self, cluster_key="pheno_leiden", fraction=0.1, random_state=42):
        """Subset to a fraction of cells per-cluster (reproducible)."""
        if cluster_key not in self.adata.obs.columns:
            raise KeyError(f"'{cluster_key}' not found in adata.obs. Run clustering first.")
        rng = np.random.default_rng(random_state)
        selected_indices = []
        for cluster in self.adata.obs[cluster_key].unique():
            idx = self.adata.obs.index[self.adata.obs[cluster_key] == cluster]
            n_selected = max(1, int(len(idx) * float(fraction)))
            chosen = rng.choice(idx, size=n_selected, replace=False)
            selected_indices.extend(chosen)
        self.new_adata = self.adata[selected_indices].copy()
        return self.new_adata

    def run_shap_explainability(self, cell_idx=None):
        """Train a RF on (subsampled) data and compute SHAP values per cluster."""
        self.log.info("Running SHAP explainability for clustering results.")
        self._folder = os.path.join(self.output_folder, "Explainability")
        self._createdir(self._folder)

        if self.new_adata is None:
            self.log.info("No subsample found; sampling 10% per cluster by default.")
            self.subset_adata_by_cluster(cluster_key="pheno_leiden", fraction=0.1, random_state=42)

        try:
            X = self._to_dense(self.new_adata.X)
            y = self.new_adata.obs['pheno_leiden'].cat.codes
            feature_names = list(self.new_adata.var_names.astype(str))

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )

            self.log.info("Training RandomForest classifier for SHAP.")
            model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=self.thread)
            model.fit(X_train, y_train)
        except Exception:
            traceback.print_exc()
            self.log.error("Error during model training.")
            raise

        try:
            self.log.info("Creating fasttreeshap explainer and computing SHAP values.")
            try:
                explainer = fasttreeshap.TreeExplainer(model, algorithm='auto', n_jobs=self.thread)
                shap_values = explainer.shap_values(X_test)
            except Exception:
                self.log.warning("fasttreeshap failed; falling back to shap.TreeExplainer.")
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
        except Exception:
            traceback.print_exc()
            self.log.error("Error during SHAP computation.")
            raise

        try:
            num_clusters = len(np.unique(y))
            sns.color_palette("husl", num_clusters)  # ensure palette can be generated

            classes = list(model.classes_)
            self.log.info(f"Saving SHAP summary plots for {len(classes)} classes.")
            if isinstance(shap_values, list):
                for index, cls in enumerate(classes):
                    cluster_label = f"Cluster_{cls}"
                    shap.summary_plot(
                        shap_values[index], X_test,
                        feature_names=feature_names, show=False
                    )
                    plt.gcf().set_facecolor('white')
                    plt.gca().grid(False)
                    plt.title(cluster_label)
                    plt.savefig(
                        os.path.join(self._folder, f"shap_summary_{cluster_label}.pdf"),
                        format='pdf', facecolor='white', bbox_inches='tight'
                    )
                    plt.close()
            else:
                plt_title = "SHAP_summary_binary"
                shap.summary_plot(
                    shap_values, X_test,
                    feature_names=feature_names, show=False
                )
                plt.gcf().set_facecolor('white')
                plt.gca().grid(False)
                plt.title(plt_title)
                plt.savefig(
                    os.path.join(self._folder, f"{plt_title}.pdf"),
                    format='pdf', facecolor='white', bbox_inches='tight'
                )
                plt.close()

            self.log.info("SHAP explainability completed and plots saved.")
        except Exception:
            traceback.print_exc()
            self.log.error("Error during SHAP plotting or saving.")
            raise
