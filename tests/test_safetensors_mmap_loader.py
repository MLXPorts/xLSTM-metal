"""Tests for zero-copy mmap safetensors loader, threaded divide-and-conquer prefetch, and asyncio API."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from xlstm_metal.mlx_jit.generate import xLSTMRunner
from xlstm_metal.mlx_jit.models.wired_xlstm import WiredxLSTM
from xlstm_metal.mlx_jit.utils.config_loader import (
    load_safetensor_shards,
    load_safetensor_shards_async,
)
from xlstm_metal.mlx_jit.utils.infer_config_from_safetensors import infer_config_from_safetensors
from xlstm_metal.mlx_jit.utils.safetensors_mmap import (
    SafetensorsMmapArena,
    inspect_safetensors_checkpoint,
    load_safetensors_mmap,
    load_safetensors_mmap_async,
)
from xlstm_metal.mlx_jit.wiring import AutoWiring


def _write_safetensors(path: Path, entries: list[tuple[str, str, tuple[int, ...], bytes]], pad_header_to: int = 8) -> None:
    """Write a spec-compliant safetensors file with exact control over offsets/padding."""
    payload = bytearray()
    header = {}
    for name, dtag, shape, raw in entries:
        start = len(payload)
        payload.extend(raw)
        end = len(payload)
        header[name] = {"dtype": dtag, "shape": list(shape), "data_offsets": [start, end]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    if pad_header_to > 1:
        rem = (8 + len(hdr_bytes)) % pad_header_to
        if rem:
            hdr_bytes += b" " * (pad_header_to - rem)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def _write_tiny_xlstm_checkpoint(root: Path, sharded: bool = True) -> dict:
    """Create a real minimal 2-block xLSTM checkpoint on disk (single-file or 2 shards)."""
    vocab, d, nh, qk_dim, ffn = 32, 256, 2, 128, 512
    cfg = {
        "vocab_size": vocab,
        "embedding_dim": d,
        "num_heads": nh,
        "num_blocks": 2,
        "qk_dim_factor": 0.5,
        "v_dim_factor": 1.0,
        "chunk_size": 16,
        "eps": 1e-6,
        "norm_eps": 1e-6,
        "gate_soft_cap": 15.0,
        "output_logit_soft_cap": 30.0,
        "ffn_proj_factor": 2.0,
        "ffn_round_up_to_multiple_of": 64,
        "mlstm_round_up_to_multiple_of": 64,
        "use_bias": False,
        "torch_dtype": "float32",
        "inference_state_dtype": "float32",
        "norm_reduction_force_float32": True,
        "mode": "inference",
    }
    (root / "config.json").write_text(json.dumps(cfg))

    rng = np.random.RandomState(42)

    def _f32(*shape):
        return (rng.randn(*shape) * 0.05).astype(np.float32)

    tensors = {
        "backbone.embeddings.weight": _f32(vocab, d),
        "backbone.out_norm.weight": (rng.randn(d) * 0.05 + 1.0).astype(np.float32),
        "lm_head.weight": _f32(vocab, d),
    }
    for i in range(2):
        p = f"backbone.blocks.{i}"
        tensors[f"{p}.norm_mlstm.weight"] = (rng.randn(d) * 0.05 + 1.0).astype(np.float32)
        tensors[f"{p}.norm_ffn.weight"] = (rng.randn(d) * 0.05 + 1.0).astype(np.float32)
        tensors[f"{p}.mlstm_layer.q.weight"] = _f32(qk_dim, d)
        tensors[f"{p}.mlstm_layer.k.weight"] = _f32(qk_dim, d)
        tensors[f"{p}.mlstm_layer.v.weight"] = _f32(d, d)
        tensors[f"{p}.mlstm_layer.igate_preact.weight"] = _f32(nh, d)
        tensors[f"{p}.mlstm_layer.igate_preact.bias"] = _f32(nh)
        tensors[f"{p}.mlstm_layer.fgate_preact.weight"] = _f32(nh, d)
        tensors[f"{p}.mlstm_layer.fgate_preact.bias"] = _f32(nh)
        tensors[f"{p}.mlstm_layer.ogate_preact.weight"] = _f32(d, d)
        tensors[f"{p}.mlstm_layer.out_proj.weight"] = _f32(d, d)
        tensors[f"{p}.mlstm_layer.multihead_norm.weight"] = (rng.randn(d) * 0.05 + 1.0).astype(np.float32)
        tensors[f"{p}.ffn.proj_up_gate.weight"] = _f32(ffn, d)
        tensors[f"{p}.ffn.proj_up.weight"] = _f32(ffn, d)
        tensors[f"{p}.ffn.proj_down.weight"] = _f32(d, ffn)

    if sharded:
        keys = sorted(tensors.keys())
        mid = len(keys) // 2
        s1_keys, s2_keys = keys[:mid], keys[mid:]
        _write_safetensors(
            root / "model-00001-of-00002.safetensors",
            [(k, "F32", tensors[k].shape, tensors[k].tobytes()) for k in s1_keys],
        )
        _write_safetensors(
            root / "model-00002-of-00002.safetensors",
            [(k, "F32", tensors[k].shape, tensors[k].tobytes()) for k in s2_keys],
        )
        weight_map = {k: "model-00001-of-00002.safetensors" for k in s1_keys}
        weight_map.update({k: "model-00002-of-00002.safetensors" for k in s2_keys})
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    else:
        _write_safetensors(
            root / "model.safetensors",
            [(k, "F32", tensors[k].shape, tensors[k].tobytes()) for k in sorted(tensors.keys())],
        )
    return tensors


def test_mmap_all_dtypes_and_unaligned_fallback(tmp_path):
    """Zero-copy mmap handles F32/F16/BF16/I32/I8 and safely falls back on odd-byte offsets."""
    f32_a = np.array([1.25, -2.5, 3.75, 0.0], dtype=np.float32)
    f16_a = np.array([0.5, -1.5, 2.0, 4.0], dtype=np.float16)
    bf16_u16 = np.array([0x3F80, 0x4000, 0xBF80, 0x4040], dtype=np.uint16)  # 1, 2, -1, 3
    i32_a = np.array([-10, 0, 42, 999], dtype=np.int32)
    i8_a = np.array([-128, -1, 0, 127], dtype=np.int8)

    # Standard 8-byte aligned checkpoint: 100% zero-copy
    aligned = tmp_path / "aligned.safetensors"
    _write_safetensors(
        aligned,
        [
            ("f32", "F32", (4,), f32_a.tobytes()),
            ("f16", "F16", (4,), f16_a.tobytes()),
            ("bf16", "BF16", (4,), bf16_u16.tobytes()),
            ("i32", "I32", (4,), i32_a.tobytes()),
            ("i8", "I8", (4,), i8_a.tobytes()),
        ],
        pad_header_to=8,
    )
    tensors, arena = load_safetensors_mmap(aligned, prefetch="blocking")
    assert arena.zero_copy_count == 5
    assert arena.copied_unaligned_count == 0
    np.testing.assert_allclose(np.array(tensors["f32"]), f32_a)
    np.testing.assert_allclose(np.array(tensors["f16"]), f16_a)
    assert tensors["bf16"].dtype == mx.bfloat16
    np.testing.assert_allclose(np.array(tensors["bf16"].astype(mx.float32)), [1.0, 2.0, -1.0, 3.0])
    np.testing.assert_array_equal(np.array(tensors["i32"]), i32_a)
    np.testing.assert_array_equal(np.array(tensors["i8"]), i8_a)
    del tensors
    arena.close()

    # Deliberately misalign data_start to odd offset (1-byte after a 1-byte I8 tensor)
    unaligned = tmp_path / "unaligned.safetensors"
    _write_safetensors(
        unaligned,
        [
            ("pad1", "I8", (1,), np.array([7], dtype=np.int8).tobytes()),
            ("bf16_odd", "BF16", (4,), bf16_u16.tobytes()),
            ("f16_odd", "F16", (4,), f16_a.tobytes()),
        ],
        pad_header_to=8,
    )
    tensors2, arena2 = load_safetensors_mmap(unaligned, prefetch="none")
    assert arena2.zero_copy_count == 1  # pad1 (itemsize 1)
    assert arena2.copied_unaligned_count == 2  # bf16_odd and f16_odd fell back cleanly
    np.testing.assert_allclose(np.array(tensors2["bf16_odd"].astype(mx.float32)), [1.0, 2.0, -1.0, 3.0])
    np.testing.assert_allclose(np.array(tensors2["f16_odd"]), f16_a)
    del tensors2
    arena2.close()


def test_corrupt_header_and_extent_rejection(tmp_path):
    """Admission rejects truncated files, oversized headers, and extent mismatches."""
    bad = tmp_path / "truncated.safetensors"
    bad.write_bytes(b"1234")
    with pytest.raises(ValueError):
        SafetensorsMmapArena(bad)

    mismatch = tmp_path / "mismatch.safetensors"
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}).encode("utf-8")
    mismatch.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
    with pytest.raises(ValueError, match="Extent mismatch"):
        SafetensorsMmapArena(mismatch)


@pytest.mark.parametrize("sharded", [True, False])
def test_sharded_and_single_file_parity_wiring_and_config_inference(tmp_path, sharded):
    """Zero-copy mmap matches mx.load bit-for-bit and supports both sharded and single-file checkpoints."""
    _write_tiny_xlstm_checkpoint(tmp_path, sharded=sharded)

    # Header-only inspection & config inference (zero payload reads)
    descs = inspect_safetensors_checkpoint(tmp_path)
    assert len(descs) == 3 + 2 * 15
    inferred = infer_config_from_safetensors(str(tmp_path))
    assert inferred["embedding_dim"] == 256
    assert inferred["vocab_size"] == 32
    assert inferred["num_blocks"] == 2
    assert inferred["num_heads"] == 2

    # Bit-exact parity between mmap loader and legacy mx.load
    t_mmap = load_safetensor_shards(str(tmp_path), use_mmap=True, prefetch="blocking")
    t_legacy = load_safetensor_shards(str(tmp_path), use_mmap=False)
    assert set(t_mmap.keys()) == set(t_legacy.keys())
    for k in t_mmap:
        mx.eval(t_mmap[k], t_legacy[k])
        assert np.max(np.abs(np.array(t_mmap[k]) - np.array(t_legacy[k]))) == 0.0

    # End-to-end WiredxLSTM + AutoWiring parity (single-file works without index JSON!)
    wiring = AutoWiring(str(tmp_path), config=json.loads((tmp_path / "config.json").read_text()))
    m_mmap = WiredxLSTM(wiring, load_weights=True, model_dir=tmp_path, use_mmap=True, prefetch="blocking")
    m_legacy = WiredxLSTM(wiring, load_weights=True, model_dir=tmp_path, use_mmap=False)

    ids = mx.array([[1, 4, 9, 2, 7]], dtype=mx.int32)
    y_mmap, st_mmap = m_mmap(ids, return_last_states=True, last_only=True)
    y_legacy, st_legacy = m_legacy(ids, return_last_states=True, last_only=True)
    mx.eval(y_mmap, y_legacy)
    assert np.max(np.abs(np.array(y_mmap) - np.array(y_legacy))) == 0.0
    for blk_m, blk_l in zip(st_mmap, st_legacy):
        for a, b in zip(blk_m, blk_l):
            assert np.max(np.abs(np.array(a) - np.array(b))) == 0.0
    m_mmap.close()


def test_asyncio_non_blocking_loader_and_runner_create_async(tmp_path):
    """Asyncio loader, WiredxLSTM.from_pretrained_async, and xLSTMRunner.create_async do not block the event loop."""
    _write_tiny_xlstm_checkpoint(tmp_path, sharded=True)

    async def _run():
        progress_events = []
        ticks = 0
        done = False

        async def _ticker():
            nonlocal ticks
            while not done:
                ticks += 1
                await asyncio.sleep(0)

        t = asyncio.create_task(_ticker())
        tensors, arena = await load_safetensors_mmap_async(
            tmp_path,
            prefetch="await",
            max_workers=4,
            chunk_bytes=16384,
            on_progress=lambda b_done, b_tot, c_done, c_tot: progress_events.append((b_done, b_tot, c_done, c_tot)),
        )
        done = True
        await t

        assert ticks >= 1
        assert len(progress_events) >= 1
        assert progress_events[-1][2] == progress_events[-1][3]
        assert len(tensors) == 3 + 2 * 15
        del tensors
        arena.close()

        # Also test load_safetensor_shards_async + WiredxLSTM.from_pretrained_async + xLSTMRunner.create_async
        d_async = await load_safetensor_shards_async(str(tmp_path), prefetch="await", max_workers=4)
        assert len(d_async) == 3 + 2 * 15

        model_async = await WiredxLSTM.from_pretrained_async(tmp_path, prefetch="await", max_workers=4)
        runner_async = await xLSTMRunner.create_async(str(tmp_path), prefetch="await", max_workers=4)
        runner_sync = xLSTMRunner(str(tmp_path), prefetch="blocking", max_workers=4)

        ids = mx.array([[3, 1, 4, 1, 5]], dtype=mx.int32)
        logits_a, _ = runner_async.forward(ids, last_only=True)
        logits_s, _ = runner_sync.forward(ids, last_only=True)
        mx.eval(logits_a, logits_s)
        assert np.max(np.abs(np.array(logits_a) - np.array(logits_s))) == 0.0

        # Background prefetch mode wait_for_weights returns telemetry cleanly
        runner_bg = xLSTMRunner(str(tmp_path), prefetch="background", max_workers=4)
        stats = runner_bg.wait_for_weights(timeout=5.0)
        assert stats is not None
        assert stats.chunks_total >= 1

        model_async.close()
        runner_async.close()
        runner_sync.close()
        runner_bg.close()

    asyncio.run(_run())
