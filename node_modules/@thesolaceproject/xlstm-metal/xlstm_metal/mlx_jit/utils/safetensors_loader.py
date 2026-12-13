#!/usr/bin/env python
"""
Direct safetensors weight loader for xLSTM-7B MAD model.

Loads HuggingFace safetensors directly into WiredMADModel without copying via
the zero-copy memory-mapped arena.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .safetensors_mmap import load_safetensors_mmap

if TYPE_CHECKING:
    from xlstm_metal.mlx_jit.models.wired_xlstm import WiredxLSTM


def load_safetensors_into_wired_model(
    model_dir: str,
    model: "WiredxLSTM",
    *,
    prefetch: str = "background",
    max_workers: Optional[int] = None,
):
    """
    Load xLSTM-7B weights directly from HuggingFace safetensors into the NCPS Wired model.

    Uses zero-copy ``mmap`` + ``mx.from_dlpack`` bindings with parallel threaded
    chunk prefetching instead of copying tensors through ``mx.array(...)``.
    """
    model_dir = Path(model_dir)

    print(f"Loading weights from HuggingFace safetensors: {model_dir}")

    hf_weights, arena = load_safetensors_mmap(
        model_dir, prefetch=prefetch, max_workers=max_workers
    )
    model._weight_arena = arena
    print(f"Mapped {len(hf_weights)} tensors across {len(arena.shard_paths)} shard(s) ({arena.zero_copy_count} zero-copy)")

    # Load embedding
    if 'backbone.embeddings.weight' in hf_weights and 'embedding' in model.blocks:
        model.blocks['embedding'].weight = hf_weights['backbone.embeddings.weight']
        print(f"✓ Loaded embedding: {hf_weights['backbone.embeddings.weight'].shape}")

    # Load blocks
    num_blocks = sum(1 for name in model.blocks.keys() if name.startswith('xlstm_'))
    print(f"Loading {num_blocks} xLSTM blocks...")

    for i in range(num_blocks):
        block_name = f'xlstm_{i}'
        if block_name not in model.blocks:
            print(f"Warning: {block_name} not found in model")
            continue

        block = model.blocks[block_name]
        hf_prefix = f'backbone.blocks.{i}'

        mlstm_mapping = {
            f'{hf_prefix}.mlstm_layer.q.weight': ('xlstm', 'q', 'weight'),
            f'{hf_prefix}.mlstm_layer.k.weight': ('xlstm', 'k', 'weight'),
            f'{hf_prefix}.mlstm_layer.v.weight': ('xlstm', 'v', 'weight'),
            f'{hf_prefix}.mlstm_layer.igate_preact.weight': ('xlstm', 'igate_preact', 'weight'),
            f'{hf_prefix}.mlstm_layer.igate_preact.bias': ('xlstm', 'igate_preact', 'bias'),
            f'{hf_prefix}.mlstm_layer.fgate_preact.weight': ('xlstm', 'fgate_preact', 'weight'),
            f'{hf_prefix}.mlstm_layer.fgate_preact.bias': ('xlstm', 'fgate_preact', 'bias'),
            f'{hf_prefix}.mlstm_layer.ogate_preact.weight': ('xlstm', 'ogate_preact', 'weight'),
            f'{hf_prefix}.mlstm_layer.out_proj.weight': ('xlstm', 'out_proj', 'weight'),
        }

        for hf_key, (module, submodule, param) in mlstm_mapping.items():
            if hf_key in hf_weights:
                target = getattr(getattr(block, module), submodule)
                setattr(target, param, hf_weights[hf_key])

        mhln_key = f'{hf_prefix}.mlstm_layer.multihead_norm.weight'
        if mhln_key in hf_weights:
            block.xlstm.multihead_norm.weight = hf_weights[mhln_key]

        norm_mlstm_key = f'{hf_prefix}.norm_mlstm.weight'
        if norm_mlstm_key in hf_weights:
            block.xlstm_norm.weight = hf_weights[norm_mlstm_key]

        norm_ffn_key = f'{hf_prefix}.norm_ffn.weight'
        if norm_ffn_key in hf_weights:
            block.ffn_norm.weight = hf_weights[norm_ffn_key]

        up_gate_key = f'{hf_prefix}.ffn.proj_up_gate.weight'
        up_key = f'{hf_prefix}.ffn.proj_up.weight'
        if up_gate_key in hf_weights and up_key in hf_weights:
            block.ffn.proj_up_gate.weight = hf_weights[up_gate_key]
            block.ffn.proj_up.weight = hf_weights[up_key]

        down_key = f'{hf_prefix}.ffn.proj_down.weight'
        if down_key in hf_weights:
            block.ffn.proj_down.weight = hf_weights[down_key]

    if 'backbone.out_norm.weight' in hf_weights and 'out_norm' in model.blocks:
        model.blocks['out_norm'].weight = hf_weights['backbone.out_norm.weight']
        print(f"✓ Loaded out_norm: {hf_weights['backbone.out_norm.weight'].shape}")

    if 'lm_head.weight' in hf_weights and 'lm_head' in model.blocks:
        model.blocks['lm_head'].weight = hf_weights['lm_head.weight']
        print(f"✓ Loaded lm_head: {hf_weights['lm_head.weight'].shape}")

    print(f"\n✅ Successfully loaded all pretrained weights from safetensors")
