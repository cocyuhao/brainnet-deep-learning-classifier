"""
BrainNet — 脑功能网络深度学习分类框架
"""

from .config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG, FEATURE_CONFIG, EXPLAIN_CONFIG
from .utils import set_seed, get_device, setup_logger
from .dataset import load_cobre_dataset, make_cobre_dataloaders

__version__ = "1.0.0"
__all__ = [
    "DATA_CONFIG", "MODEL_CONFIG", "TRAIN_CONFIG",
    "FEATURE_CONFIG", "EXPLAIN_CONFIG",
    "set_seed", "get_device", "setup_logger",
    "load_cobre_dataset", "make_cobre_dataloaders",
]
