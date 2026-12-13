"""xLSTM-Metal: High-performance xLSTM for Apple Silicon (MLX & Metal).

Quick start::

    from xlstm_metal import xLSTMRunner, TokenizerBlock, TokenizerConfig

    runner = xLSTMRunner("xlstm_7b_model")
    tokenizer = TokenizerBlock(TokenizerConfig(model_path="xlstm_7b_model"))
"""

from __future__ import annotations

from typing import Any

__version__ = "0.4.0"

_LAZY_EXPORTS = {
    "xLSTMRunner": ("xlstm_metal.mlx_jit.generate", "xLSTMRunner"),
    "WiredxLSTM": ("xlstm_metal.mlx_jit.models.wired_xlstm", "WiredxLSTM"),
    "ServerConfig": ("xlstm_metal.mlx_jit.server", "ServerConfig"),
    "xLSTMOpenAIServer": ("xlstm_metal.mlx_jit.server", "xLSTMOpenAIServer"),
    "TokenizerBlock": ("xlstm_metal.mlx_jit.tokenizer", "TokenizerBlock"),
    "TokenizerConfig": ("xlstm_metal.mlx_jit.tokenizer", "TokenizerConfig"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'xlstm_metal' has no attribute {name!r}")
    module_name, attr_name = target
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = [
    "__version__",
    "xLSTMRunner",
    "WiredxLSTM",
    "ServerConfig",
    "xLSTMOpenAIServer",
    "TokenizerBlock",
    "TokenizerConfig",
]
