"""
xLSTM Inference Utilities

Configuration loading, weight loading, and checkpoint inference.
"""

from .config_loader import (
    load_config,
    get_mlstm_config,
    load_safetensor_shards,
    load_safetensor_shards_async,
)
from .infer_config_from_checkpoint import infer_config_from_checkpoint
from .infer_config_from_safetensors import infer_config_from_safetensors
from .safetensors_loader import load_safetensors_into_wired_model
from .safetensors_mmap import (
    PrefetchStats,
    SafetensorsMmapArena,
    TensorDescriptor,
    inspect_safetensors_checkpoint,
    load_safetensors_mmap,
    load_safetensors_mmap_async,
)
from .weight_loader import load_npz_weights_to_block, load_weights_into_wired_model
from .dtype_utils import as_dtype, resolve_dtype

__all__ = [
    'load_config',
    'get_mlstm_config',
    'load_safetensor_shards',
    'load_safetensor_shards_async',
    'infer_config_from_checkpoint',
    'infer_config_from_safetensors',
    'load_safetensors_into_wired_model',
    'PrefetchStats',
    'SafetensorsMmapArena',
    'TensorDescriptor',
    'inspect_safetensors_checkpoint',
    'load_safetensors_mmap',
    'load_safetensors_mmap_async',
    'load_npz_weights_to_block',
    'load_weights_into_wired_model',
    'as_dtype',
    'resolve_dtype',
]
