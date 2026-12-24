"""Marketing Mix Model & Budget Optimizer (portfolio project, synthetic data)."""
from .data import CHANNELS, GroundTruth, generate, true_roi
from .model import MMM
from .transforms import geometric_adstock, hill

__all__ = ["CHANNELS", "GroundTruth", "generate", "true_roi", "MMM", "geometric_adstock", "hill"]
__version__ = "1.0.0"
