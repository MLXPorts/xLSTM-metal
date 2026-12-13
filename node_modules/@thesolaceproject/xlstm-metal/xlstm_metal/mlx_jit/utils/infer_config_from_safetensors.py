#!/usr/bin/env python
"""
Config inference from safetensors checkpoint.

Derives model architecture parameters directly from tensor shapes in the checkpoint,
making the model loading fully model-agnostic.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

from .safetensors_mmap import inspect_safetensors_checkpoint


def _infer_gate_soft_cap_default() -> float:
    """Default gate soft cap value."""
    return 15.0


def _infer_norm_eps_default() -> float:
    """Default normalization epsilon."""
    return 1e-6


def infer_config_from_safetensors(model_dir: str) -> Dict[str, Any]:
    """
    Infer complete model configuration from safetensors checkpoint headers.

    Reads only the JSON headers (~4 KiB per shard, zero payload I/O) in parallel
    across all shards (or a single ``model.safetensors`` file) to derive all
    architectural parameters.

    Args:
        model_dir: Path to model directory with safetensors

    Returns:
        Dict with inferred configuration

    Raises:
        FileNotFoundError: If no safetensors checkpoint is found
        ValueError: If required tensors missing or shapes inconsistent
    """
    descriptors = inspect_safetensors_checkpoint(model_dir)

    def get_shape(name: str) -> Tuple[int, ...]:
        desc = descriptors.get(name)
        if desc is None:
            raise ValueError(f"Required tensor not found: {name}")
        return desc.shape

    # Derive top-level dims from well-known tensor names
    emb_shape = get_shape("backbone.embeddings.weight")
    lm_head_shape = get_shape("lm_head.weight")
    vocab_size, d_model = emb_shape

    if lm_head_shape != (vocab_size, d_model):
        raise ValueError(f"LM head shape {lm_head_shape} doesn't match embedding {emb_shape}")

    # Count number of blocks across all shards
    block_ids = set()
    for tname in descriptors.keys():
        if tname.startswith("backbone.blocks."):
            parts = tname.split(".")
            if len(parts) >= 3 and parts[2].isdigit():
                block_ids.add(int(parts[2]))

    if not block_ids:
        raise ValueError("No blocks found in checkpoint")

    num_blocks = max(block_ids) + 1

    # Per-layer dims and head structure from first block
    block_0_prefix = "backbone.blocks.0"

    # Q, K, V projections
    q_shape = get_shape(f"{block_0_prefix}.mlstm_layer.q.weight")
    k_shape = get_shape(f"{block_0_prefix}.mlstm_layer.k.weight")
    v_shape = get_shape(f"{block_0_prefix}.mlstm_layer.v.weight")

    qk_dim, _ = q_shape
    v_out, v_in = v_shape

    if v_in != d_model or v_out != d_model:
        raise ValueError(f"V projection shape {v_shape} doesn't match d_model {d_model}")

    # Gating heads (igate/fgate)
    ig_w_shape = get_shape(f"{block_0_prefix}.mlstm_layer.igate_preact.weight")
    ig_b_desc = descriptors.get(f"{block_0_prefix}.mlstm_layer.igate_preact.bias")
    fg_w_shape = get_shape(f"{block_0_prefix}.mlstm_layer.fgate_preact.weight")
    fg_b_desc = descriptors.get(f"{block_0_prefix}.mlstm_layer.fgate_preact.bias")

    num_gate_heads = ig_b_desc.shape[0] if ig_b_desc is not None else ig_w_shape[0]
    fg_heads = fg_b_desc.shape[0] if fg_b_desc is not None else fg_w_shape[0]
    if fg_heads != num_gate_heads:
        raise ValueError(f"Inconsistent gate head counts: igate {num_gate_heads}, fgate {fg_heads}")

    # Output proj
    out_proj_shape = get_shape(f"{block_0_prefix}.mlstm_layer.out_proj.weight")
    if out_proj_shape != (d_model, d_model):
        raise ValueError(f"Output proj shape {out_proj_shape} doesn't match d_model {d_model}")

    # FFN shapes
    up_gate_shape = get_shape(f"{block_0_prefix}.ffn.proj_up_gate.weight")
    up_shape = get_shape(f"{block_0_prefix}.ffn.proj_up.weight")
    down_shape = get_shape(f"{block_0_prefix}.ffn.proj_down.weight")

    ffn_hidden = up_shape[0]
    if up_gate_shape[0] != ffn_hidden or down_shape[1] != ffn_hidden or down_shape[0] != d_model:
        raise ValueError(f"Inconsistent FFN shapes: up_gate {up_gate_shape}, up {up_shape}, down {down_shape}")

    # Derive factors
    qk_dim_factor = qk_dim / d_model
    v_dim_factor = 1.0  # by design in xLSTM
    ffn_proj_factor = ffn_hidden / d_model
    use_bias = (ig_b_desc is not None) and (fg_b_desc is not None)

    return {
        "embedding_dim": d_model,
        "vocab_size": vocab_size,
        "num_blocks": num_blocks,
        "qk_dim_factor": float(qk_dim_factor),
        "v_dim_factor": float(v_dim_factor),
        "ffn_proj_factor": float(ffn_proj_factor),
        "num_heads": int(num_gate_heads),
        "gate_soft_cap": _infer_gate_soft_cap_default(),
        "norm_eps": _infer_norm_eps_default(),
        "use_bias": use_bias,
        # Runtime defaults (not derived from weights)
        "output_logit_soft_cap": 30.0,
        "chunk_size": 64,
    }
