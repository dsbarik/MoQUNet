from .base import BaseBrainDataset
from .multimodal import MultiModalDataset

__all__ = ["BaseBrainDataset", "MultiModalDataset"]

try:
    from .image import ImageDataset
    __all__.append("ImageDataset")
except ImportError:
    pass

try:
    from .patch import PatchDataset
    __all__.append("PatchDataset")
except ImportError:
    pass
