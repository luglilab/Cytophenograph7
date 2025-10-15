from .base import VisualizationBase
from .viz_embeddings import VizEmbeddings
from .viz_clustering import VizClustering
from .viz_general import VizGeneral

class Visualization(VizEmbeddings, VizClustering, VizGeneral, VisualizationBase):
    """Public class combining all visualization mixins."""
    pass

__all__ = ["Visualization"]