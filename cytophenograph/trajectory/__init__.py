from .base import TrajectoryBase
from .viz import TrajectoryViz

class StreamTrajectory(TrajectoryViz, TrajectoryBase):
    """
    Public class combining trajectory computation + plotting.
    Inherits plotting first so its methods are visible on the combined class.
    """
    pass

__all__ = ["StreamTrajectory"]