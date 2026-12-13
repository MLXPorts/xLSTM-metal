"""Strict numerical parity tests for Metal 4 (MPP), simdgroup_matrix, fused recurrent loop, RMSNorm, and SoftCap."""

from __future__ import annotations

import json
import math

import mlx.core as mx
import numpy as np
import pytest

from tests.parity.canonical_reference import (
    canonical_mlstm_recurrent_sequence,
    canonical_multihead_layernorm,
    canonical_multihead_rmsnorm,
    canonical_rmsnorm,
    canonical_soft_cap,
)
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_block import mLSTMBlock
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.forward import (
    mlstm_chunkwise_parallel_fw_Hintra_metal,
    mlstm_chunkwise_recurrent_fw_C_metal,
)
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.mlstm_neuron import mLSTMNeuron
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.mlstm_parallel_kernel_cell import (
    mLSTMParallelKernelCell,
)
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.mlstm_recurrent_kernel_cell import (
    mLSTMRecurrentKernelCell,
    mlstm_recurrent_step_loop_metal,
)
from xlstm_metal.mlx_jit.blocks.rms_norm import (
    MultiHeadLayerNormCell,
    MultiHeadRMSNormCell,
    RMSNormCell,
)
from xlstm_metal.mlx_jit.blocks.soft_cap.softcap import SoftCapCell
from xlstm_metal.mlx_jit.generate import xLSTMRunner
from xlstm_metal.mlx_jit.models.wired_xlstm import WiredxLSTM
from xlstm_metal.mlx_jit.utils.dtype_utils import as_dtype
from xlstm_metal.mlx_jit.wiring import AutoWiring


def _make_inputs(B: int, NH: int, S: int, DHQK: int, DHHV: int, dtype: mx.Dtype, seed: int = 42, gate_scale: float = 1.0):
    mx.random.seed(seed)
    q = mx.random.normal((B, NH, S, DHQK)).astype(dtype)
    k = mx.random.normal((B, NH, S, DHQK)).astype(dtype)
    v = mx.random.normal((B, NH, S, DHHV)).astype(dtype)
    i_p = mx.clip(mx.random.normal((B, NH, S)) * gate_scale, -15.0, 15.0).astype(dtype)
    f_p = mx.clip(mx.random.normal((B, NH, S)) * gate_scale, -15.0, 15.0).astype(dtype)
    mx.eval(q, k, v, i_p, f_p)
    return q, k, v, i_p, f_p


def _make_state(B: int, NH: int, DHQK: int, DHHV: int, state_dtype: mx.Dtype, seed: int = 123):
    mx.random.seed(seed)
    c0 = (mx.random.normal((B, NH, DHQK, DHHV)) * 0.1).astype(state_dtype)
    n0 = (mx.random.normal((B, NH, DHQK)) * 0.1).astype(state_dtype)
    m0 = mx.random.normal((B, NH)).astype(state_dtype)
    mx.eval(c0, n0, m0)
    return (c0, n0, m0), (np.array(c0.astype(mx.float32)), np.array(n0.astype(mx.float32)), np.array(m0.astype(mx.float32))[:, :, None])


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-5), (mx.float16, 3e-3), (mx.bfloat16, 3e-2)])
@pytest.mark.parametrize("cols", [16, 32, 512, 4096])
def test_rmsnorm_simd_sum_parity(dtype, tol, cols):
    mx.random.seed(0)
    x = mx.random.normal((2, 5, cols)).astype(dtype)
    norm = RMSNormCell(dims=cols, eps=1e-6, force_float32_reductions=True, param_dtype=dtype)
    norm.weight = (mx.random.normal((cols,)) * 0.2 + 1.0).astype(mx.float32)
    y = norm(x)
    mx.eval(y)
    ref = canonical_rmsnorm(np.array(x.astype(mx.float32)), eps=1e-6, weight=np.array(norm.weight))
    np.testing.assert_allclose(np.array(y.astype(mx.float32)), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-5), (mx.float16, 3e-3), (mx.bfloat16, 3e-2)])
def test_multihead_rmsnorm_parity(dtype, tol):
    mx.random.seed(1)
    x = mx.random.normal((2, 4, 8, 512)).astype(dtype)
    norm = MultiHeadRMSNormCell(num_heads=8, head_dim=512, eps=1e-6, force_float32_reductions=True, param_dtype=dtype)
    norm.weight = (mx.random.normal((8 * 512,)) * 0.2 + 1.0).astype(mx.float32)
    y = norm(x)
    mx.eval(y)
    ref = canonical_multihead_rmsnorm(np.array(x.astype(mx.float32)), eps=1e-6, weight=np.array(norm.weight))
    np.testing.assert_allclose(np.array(y.astype(mx.float32)), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-5), (mx.float16, 2e-2), (mx.bfloat16, 2e-1)])
@pytest.mark.parametrize("shape", [(1, 8, 1), (2, 16, 8), (1, 50304)])
def test_softcap_parity(dtype, tol, shape):
    mx.random.seed(2)
    x = (mx.random.normal(shape) * 10.0).astype(dtype)
    if x.ndim == 3:
        x = x.transpose(0, 2, 1)
    cap_cell = SoftCapCell(cap_value=15.0)
    y = cap_cell(x)
    mx.eval(y)
    ref = canonical_soft_cap(np.array(x.astype(mx.float32)), 15.0)
    np.testing.assert_allclose(np.array(y.astype(mx.float32)), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,rtol,atol", [(mx.float32, 1e-4, 1e-4), (mx.float16, 2e-2, 2e-2)])
@pytest.mark.parametrize("B,NH,S,DHQK,DHHV", [(1, 1, 1, 16, 16), (2, 4, 17, 64, 128), (1, 8, 63, 256, 512)])
@pytest.mark.parametrize("use_init", [False, True])
def test_recurrent_loop_metal_vs_canonical(dtype, rtol, atol, B, NH, S, DHQK, DHHV, use_init):
    q, k, v, i_p, f_p = _make_inputs(B, NH, S, DHQK, DHHV, dtype, gate_scale=3.0)
    st_in, st_np = _make_state(B, NH, DHQK, DHHV, mx.float32) if use_init else (None, None)

    h_ref, (c_ref, n_ref, m_ref) = canonical_mlstm_recurrent_sequence(
        np.array(q.astype(mx.float32)),
        np.array(k.astype(mx.float32)),
        np.array(v.astype(mx.float32)),
        np.array(i_p.astype(mx.float32)),
        np.array(f_p.astype(mx.float32)),
        eps=1e-6,
        state=st_np,
    )

    cell_metal = mLSTMRecurrentKernelCell(NH, DHQK, DHHV, compute_dtype=dtype, state_dtype=mx.float32, backend="metal")
    h_m, (c_m, n_m, m_m) = cell_metal(q, k, v, i_p, f_p, st_in)
    mx.eval(h_m, c_m, n_m, m_m)

    np.testing.assert_allclose(np.array(h_m.astype(mx.float32)), h_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.array(c_m), c_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(n_m), n_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(m_m), m_ref.squeeze(-1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", ["mpp", "simdgroup", "legacy"])
@pytest.mark.parametrize("dtype,rtol,atol", [(mx.float32, 2e-3, 5e-4), (mx.float16, 3e-2, 3e-2)])
@pytest.mark.parametrize(
    "B,NH,S,DHQK,DHHV,L",
    [
        (1, 1, 32, 16, 16, 16),
        (2, 4, 128, 64, 128, 64),
        (1, 8, 256, 256, 512, 64),
    ],
)
@pytest.mark.parametrize("use_init", [False, True])
def test_chunkwise_backends_vs_canonical(backend, dtype, rtol, atol, B, NH, S, DHQK, DHHV, L, use_init):
    if backend == "legacy" and (DHQK > 64 or dtype == mx.float16):
        pytest.skip("Legacy scalar kernel is only tested at small/medium float32 shapes")

    q, k, v, i_p, f_p = _make_inputs(B, NH, S, DHQK, DHHV, dtype, seed=42, gate_scale=3.0)
    st_in, st_np = _make_state(B, NH, DHQK, DHHV, mx.float32) if use_init else (None, None)

    h_ref, (c_ref, n_ref, m_ref) = canonical_mlstm_recurrent_sequence(
        np.array(q.astype(mx.float32)),
        np.array(k.astype(mx.float32)),
        np.array(v.astype(mx.float32)),
        np.array(i_p.astype(mx.float32)),
        np.array(f_p.astype(mx.float32)),
        eps=1e-6,
        state=st_np,
    )

    cell = mLSTMParallelKernelCell(
        num_heads=NH,
        qk_dim_per_head=DHQK,
        v_dim_per_head=DHHV,
        chunk_size=L,
        compute_dtype=dtype,
        state_dtype=mx.float32,
        kernel_backend=backend,
    )
    h_out, (c_out, n_out, m_out) = cell(q, k, v, i_p, f_p, st_in)
    mx.eval(h_out, c_out, n_out, m_out)

    np.testing.assert_allclose(np.array(h_out.astype(mx.float32)), h_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.array(c_out), c_ref, rtol=1e-3 if dtype == mx.float16 else 1e-4, atol=2e-3 if dtype == mx.float16 else 1e-4)
    np.testing.assert_allclose(np.array(n_out), n_ref, rtol=1e-3 if dtype == mx.float16 else 1e-4, atol=2e-3 if dtype == mx.float16 else 1e-4)
    np.testing.assert_allclose(np.array(m_out), m_ref.squeeze(-1), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["mpp", "simdgroup"])
def test_save_states_every_nth_chunk_and_extreme_gates(backend):
    B, NH, S, DHQK, DHHV, L = 2, 4, 256, 64, 128, 64
    NC = S // L
    mx.random.seed(99)
    q = mx.random.normal((B, NH, S, DHQK))
    k = mx.random.normal((B, NH, S, DHQK))
    v = mx.random.normal((B, NH, S, DHHV))
    # Extreme soft-capped preactivations at +/-15
    i_p = mx.where(mx.random.normal((B, NH, S)) > 0, mx.array(15.0), mx.array(-15.0))
    f_p = mx.where(mx.random.normal((B, NH, S)) > 0, mx.array(15.0), mx.array(-15.0))
    mx.eval(q, k, v, i_p, f_p)

    cs1, ns1, ms1 = mlstm_chunkwise_recurrent_fw_C_metal(k, v, f_p, i_p, None, None, None, NC, L, save_states_every_nth_chunk=1, backend=backend)
    cs2, ns2, ms2 = mlstm_chunkwise_recurrent_fw_C_metal(k, v, f_p, i_p, None, None, None, NC, L, save_states_every_nth_chunk=2, backend=backend)
    mx.eval(cs1, ns1, ms1, cs2, ns2, ms2)

    assert cs2.shape == (B, NH, (NC // 2 + 1) * DHQK, DHHV)
    np.testing.assert_allclose(np.array(cs2[:, :, -DHQK:, :]), np.array(cs1[:, :, -DHQK:, :]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(ns2[:, :, -DHQK:]), np.array(ns1[:, :, -DHQK:]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(ms2[:, :, -1]), np.array(ms1[:, :, -1]), rtol=1e-5, atol=1e-5)

    vecB = mx.cumsum(-mx.logaddexp(mx.array(0.0), -f_p.reshape(B, NH, NC, L)), axis=-1)
    h_out, _, _ = mlstm_chunkwise_parallel_fw_Hintra_metal(
        q, k, v, cs1, ns1, ms1, i_p.reshape(B, NH, NC, L), vecB, NC, L, qk_scale=DHQK ** -0.5, backend=backend
    )
    mx.eval(h_out)
    assert not np.any(np.isnan(np.array(h_out)))
    h_ref, _ = canonical_mlstm_recurrent_sequence(np.array(q), np.array(k), np.array(v), np.array(i_p), np.array(f_p), eps=1e-6)
    np.testing.assert_allclose(np.array(h_out), h_ref, rtol=5e-4, atol=5e-4)


@pytest.mark.parametrize("backend", ["auto", "mpp", "simdgroup"])
@pytest.mark.parametrize("use_init", [False, True])
def test_unaligned_sequence_chunkwise_plus_recurrent_tail(backend, use_init):
    """Test S=100, L=64 where mLSTMParallelKernelCell runs full chunks + exact recurrent tail."""
    B, NH, S, DHQK, DHHV, L = 1, 4, 100, 64, 128, 64
    q, k, v, i_p, f_p = _make_inputs(B, NH, S, DHQK, DHHV, mx.float32, seed=7, gate_scale=2.0)
    st_in, st_np = _make_state(B, NH, DHQK, DHHV, mx.float32) if use_init else (None, None)
    h_ref, (c_ref, n_ref, m_ref) = canonical_mlstm_recurrent_sequence(
        np.array(q), np.array(k), np.array(v), np.array(i_p), np.array(f_p), eps=1e-6, state=st_np
    )

    # 1. Direct mLSTMParallelKernelCell on unaligned S=100 must produce exact unpadded carry
    par = mLSTMParallelKernelCell(NH, DHQK, DHHV, chunk_size=L, kernel_backend=backend)
    h_par, (c_par, n_par, m_par) = par(q, k, v, i_p, f_p, st_in)
    mx.eval(h_par, c_par, n_par, m_par)
    assert h_par.shape == (B, NH, S, DHHV)
    np.testing.assert_allclose(np.array(h_par), h_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(c_par), c_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(n_par), n_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(m_par), m_ref.squeeze(-1), rtol=1e-5, atol=1e-5)

    # 2. Manual chunk (0..64) + fused Metal recurrent tail (64..100) must match bit-for-bit
    rec = mLSTMRecurrentKernelCell(NH, DHQK, DHHV, backend="metal")
    h1, st1 = par(q[:, :, :64, :], k[:, :, :64, :], v[:, :, :64, :], i_p[:, :, :64], f_p[:, :, :64], st_in)
    h2, (c2, n2, m2) = rec(q[:, :, 64:, :], k[:, :, 64:, :], v[:, :, 64:, :], i_p[:, :, 64:], f_p[:, :, 64:], st1)
    h_hyb = mx.concatenate([h1, h2], axis=2)
    mx.eval(h_hyb, c2, n2, m2)
    assert np.max(np.abs(np.array(h_par) - np.array(h_hyb))) == 0.0
    assert np.max(np.abs(np.array(c_par) - np.array(c2))) == 0.0
    assert np.max(np.abs(np.array(n_par) - np.array(n2))) == 0.0
    assert np.max(np.abs(np.array(m_par) - np.array(m2))) == 0.0

    # 3. Direct mLSTMParallelKernelCell on S < L (S=37) must also route to exact recurrent tail
    h_short, (c_short, n_short, m_short) = par(
        q[:, :, :37, :], k[:, :, :37, :], v[:, :, :37, :], i_p[:, :, :37], f_p[:, :, :37], st_in
    )
    h_rec_s, (c_rec_s, n_rec_s, m_rec_s) = rec(
        q[:, :, :37, :], k[:, :, :37, :], v[:, :, :37, :], i_p[:, :, :37], f_p[:, :, :37], st_in
    )
    mx.eval(h_short, c_short, n_short, m_short, h_rec_s, c_rec_s, n_rec_s, m_rec_s)
    assert np.max(np.abs(np.array(h_short) - np.array(h_rec_s))) == 0.0
    assert np.max(np.abs(np.array(c_short) - np.array(c_rec_s))) == 0.0
    assert np.max(np.abs(np.array(n_short) - np.array(n_rec_s))) == 0.0
    assert np.max(np.abs(np.array(m_short) - np.array(m_rec_s))) == 0.0


def test_mlstm_block_prefill_and_decode_parity():
    """Verify full mLSTMBlock prefill (S=128) + decode (S=1) with default Metal kernels vs MLX recurrent."""
    mx.random.seed(11)
    block = mLSTMBlock(
        block_index=0,
        embedding_dim=256,
        num_heads=4,
        chunk_size=64,
        compute_dtype=mx.float32,
        state_dtype=mx.float32,
    )
    x_pre = mx.random.normal((1, 128, 256))
    x_dec = mx.random.normal((1, 1, 256))
    mx.eval(block.parameters(), x_pre, x_dec)

    # Default Metal path (auto chunkwise for prefill + fused Metal recurrent loop for decode)
    y_pre_m, st_m = block(x_pre)
    y_dec_m, st_m2 = block(x_dec, st_m)
    mx.eval(y_pre_m, y_dec_m, st_m2[0], st_m2[1], st_m2[2])

    # Pure MLX sequential reference on the exact same block weights
    block.mlstm_cell.kernel_mode = "recurrent"
    block.mlstm_cell.recurrent_kernel.backend = "mlx"
    y_pre_x, st_x = block(x_pre)
    y_dec_x, st_x2 = block(x_dec, st_x)
    mx.eval(y_pre_x, y_dec_x, st_x2[0], st_x2[1], st_x2[2])

    np.testing.assert_allclose(np.array(y_pre_m), np.array(y_pre_x), rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(np.array(y_dec_m), np.array(y_dec_x), rtol=2e-4, atol=2e-4)
    for a, b in zip(st_m2, st_x2):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=1e-4, atol=1e-4)


def test_as_dtype_zero_copy_contract():
    """Verify as_dtype is a true zero-copy no-op when dtype already matches."""
    x = mx.ones((256, 256), dtype=mx.float32)
    mx.eval(x)
    before = mx.get_active_memory()
    y = as_dtype(x, mx.float32)
    mx.eval(y)
    after = mx.get_active_memory()
    assert y is x
    assert after == before

    # Mismatched dtype must convert cleanly
    z = as_dtype(x, mx.float16)
    mx.eval(z)
    assert z.dtype == mx.float16


@pytest.mark.parametrize("L", [16, 64])
def test_log1p_saturated_forget_gates_and_single_source_vecB(L):
    """Saturated f=15.0 must stay accurate to <1e-10 via 4-term log1p polynomial, and simdgroup/mpp vecB must match bit-for-bit."""
    B, NH, NC, DHQK, DHHV = 1, 2, 2, 64, 128
    S = NC * L
    mx.random.seed(5)
    k = mx.random.normal((B, NH, S, DHQK))
    v = mx.random.normal((B, NH, S, DHHV))
    i_p = mx.zeros((B, NH, S))
    f_p = mx.full((B, NH, S), 15.0, dtype=mx.float32)
    mx.eval(k, v, i_p, f_p)

    cs_sg, ns_sg, ms_sg, vb_sg = mlstm_chunkwise_recurrent_fw_C_metal(
        k, v, f_p, i_p, None, None, None, NC, L, backend="simdgroup", return_vecB=True
    )
    cs_mp, ns_mp, ms_mp, vb_mp = mlstm_chunkwise_recurrent_fw_C_metal(
        k, v, f_p, i_p, None, None, None, NC, L, backend="mpp", return_vecB=True
    )
    mx.eval(cs_sg, ns_sg, ms_sg, vb_sg, cs_mp, ns_mp, ms_mp, vb_mp)

    # Exact FP64 logsigmoid(15.0) = -log1p(exp(-15.0))
    flog_exact = -math.log1p(math.exp(-15.0))
    ref_vecB = np.cumsum(np.full((L,), flog_exact, dtype=np.float64)).astype(np.float32)
    vb_sg_np = np.array(vb_sg)
    vb_mp_np = np.array(vb_mp)

    assert np.max(np.abs(vb_sg_np - vb_mp_np)) == 0.0
    assert np.max(np.abs(vb_sg_np - ref_vecB[None, None, None, :])) < 1e-10


@pytest.mark.parametrize("backend", ["simdgroup", "mpp", "auto"])
def test_mixed_fp16_compute_fp32_state_chunkwise(backend):
    """Phase 2 must consume fp32 C states directly alongside fp16 Q/K/V without FP16 state truncation."""
    B, NH, S, DHQK, DHHV, L = 1, 4, 128, 64, 128, 64
    q, k, v, i_p, f_p = _make_inputs(B, NH, S, DHQK, DHHV, mx.float16, seed=31, gate_scale=2.0)
    # Initial C state with fine fp32 precision (and large dynamic range inside fp32)
    st_in, st_np = _make_state(B, NH, DHQK, DHHV, mx.float32, seed=77)
    c0, n0, m0 = st_in
    c0 = c0 * 50.0
    st_in = (c0, n0, m0)
    st_np = (np.array(c0), st_np[1], st_np[2])
    mx.eval(c0)

    h_ref, (c_ref, n_ref, m_ref) = canonical_mlstm_recurrent_sequence(
        np.array(q.astype(mx.float32)),
        np.array(k.astype(mx.float32)),
        np.array(v.astype(mx.float32)),
        np.array(i_p.astype(mx.float32)),
        np.array(f_p.astype(mx.float32)),
        eps=1e-6,
        state=st_np,
    )

    cell = mLSTMParallelKernelCell(
        num_heads=NH,
        qk_dim_per_head=DHQK,
        v_dim_per_head=DHHV,
        chunk_size=L,
        compute_dtype=mx.float16,
        state_dtype=mx.float32,
        kernel_backend=backend,
    )
    h_out, (c_out, n_out, m_out) = cell(q, k, v, i_p, f_p, st_in)
    mx.eval(h_out, c_out, n_out, m_out)

    assert h_out.dtype == mx.float16
    assert c_out.dtype == mx.float32
    assert n_out.dtype == mx.float32
    assert m_out.dtype == mx.float32
    np.testing.assert_allclose(np.array(h_out.astype(mx.float32)), h_ref, rtol=3e-2, atol=3e-2)
    np.testing.assert_allclose(np.array(c_out), c_ref, rtol=2e-3, atol=5e-3)
    np.testing.assert_allclose(np.array(n_out), n_ref, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(np.array(m_out), m_ref.squeeze(-1), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
@pytest.mark.parametrize("S", [1, 16, 63])
@pytest.mark.parametrize("use_init", [False, True])
def test_recurrent_denom_prepass_bit_exact(dtype, S, use_init):
    """Split denom[S] pre-pass + C-only strip loop must be bit-exact vs single-kernel recurrent loop."""
    B, NH, DHQK, DHHV = 1, 8, 256, 512
    q, k, v, i_p, f_p = _make_inputs(B, NH, S, DHQK, DHHV, dtype, seed=19, gate_scale=3.0)
    st_in, _ = _make_state(B, NH, DHQK, DHHV, mx.float32, seed=29) if use_init else (None, None)
    c0, n0, m0 = st_in if st_in is not None else (
        mx.zeros((B, NH, DHQK, DHHV), dtype=mx.float32),
        mx.zeros((B, NH, DHQK), dtype=mx.float32),
        mx.zeros((B, NH), dtype=mx.float32),
    )

    h0, (c_out0, n_out0, m_out0) = mlstm_recurrent_step_loop_metal(
        q, k, v, i_p, f_p, state=(c0, n0, m0), state_dtype=mx.float32, split_denom=False
    )
    h1, (c_out1, n_out1, m_out1) = mlstm_recurrent_step_loop_metal(
        q, k, v, i_p, f_p, state=(c0, n0, m0), state_dtype=mx.float32, split_denom=True
    )
    mx.eval(h0, c_out0, n_out0, m_out0, h1, c_out1, n_out1, m_out1)

    assert np.max(np.abs(np.array(h0.astype(mx.float32)) - np.array(h1.astype(mx.float32)))) == 0.0
    assert np.max(np.abs(np.array(c_out0) - np.array(c_out1))) == 0.0
    assert np.max(np.abs(np.array(n_out0) - np.array(n_out1))) == 0.0
    assert np.max(np.abs(np.array(m_out0) - np.array(m_out1))) == 0.0


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-5), (mx.float16, 3e-3), (mx.bfloat16, 3e-2)])
@pytest.mark.parametrize("cols", [16, 512, 4096])
def test_rmsnorm_fused_residual_and_head_major(dtype, tol, cols):
    """Fused residual+RMSNorm matches separate add+norm, and head_major MultiHeadRMSNorm is bit-exact."""
    mx.random.seed(13)
    x = mx.random.normal((2, 4, cols)).astype(dtype)
    r = mx.random.normal((2, 4, cols)).astype(dtype)
    norm = RMSNormCell(dims=cols, eps=1e-6, force_float32_reductions=True, param_dtype=dtype)
    norm.weight = (mx.random.normal((cols,)) * 0.2 + 1.0).astype(mx.float32)

    y_fused, res_fused = norm.forward_with_residual(x, r)
    res_sep = x + r
    y_sep = norm(res_sep)
    mx.eval(y_fused, res_fused, y_sep, res_sep)

    np.testing.assert_allclose(np.array(res_fused.astype(mx.float32)), np.array(res_sep.astype(mx.float32)), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.array(y_fused.astype(mx.float32)), np.array(y_sep.astype(mx.float32)), rtol=tol, atol=tol)

    # Single-kernel head_major MultiHeadRMSNorm vs transposed reference
    if cols == 512:
        h = mx.random.normal((2, 8, 5, 512)).astype(dtype)  # [B, NH, S, DH]
        mh = MultiHeadRMSNormCell(num_heads=8, head_dim=512, eps=1e-6, force_float32_reductions=True, param_dtype=dtype)
        mh.weight = (mx.random.normal((8 * 512,)) * 0.2 + 1.0).astype(mx.float32)
        y_hm = mh(h, head_major=True)  # [B, S, NH*DH]
        y_ref = mh(h.transpose(0, 2, 1, 3), head_major=False).reshape(2, 5, 8 * 512)
        mx.eval(y_hm, y_ref)
        assert np.max(np.abs(np.array(y_hm.astype(mx.float32)) - np.array(y_ref.astype(mx.float32)))) == 0.0


def test_last_only_readout_and_no_softmax_sampler(tmp_path):
    """WiredxLSTM(last_only=True) matches full[:, -1:, :] and generate_next_token handles greedy/top-k/top-p without softmax."""
    index = {
        "weight_map": {
            "backbone.embeddings.weight": "model.safetensors",
            "backbone.blocks.0.mlstm_layer.q.weight": "model.safetensors",
            "backbone.blocks.0.ffn.proj_up.weight": "model.safetensors",
            "backbone.blocks.0.norm_mlstm.weight": "model.safetensors",
            "backbone.blocks.0.norm_ffn.weight": "model.safetensors",
            "backbone.out_norm.weight": "model.safetensors",
            "lm_head.weight": "model.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    cfg = {
        "vocab_size": 32,
        "embedding_dim": 64,
        "num_heads": 2,
        "num_blocks": 1,
        "qk_dim_factor": 0.5,
        "v_dim_factor": 1.0,
        "chunk_size": 16,
        "eps": 1e-6,
        "norm_eps": 1e-6,
        "gate_soft_cap": 15.0,
        "output_logit_soft_cap": 30.0,
        "ffn_proj_factor": 2.0,
        "ffn_round_up_to_multiple_of": 32,
        "mode": "inference",
    }
    mx.random.seed(17)
    wiring = AutoWiring(str(tmp_path), config=cfg)
    model = WiredxLSTM(wiring=wiring, load_weights=False, compute_dtype=mx.float32, state_dtype=mx.float32)
    ids = mx.array([[1, 5, 3, 9, 2, 7, 4, 8, 6, 10]], dtype=mx.int32)
    mx.eval(model.parameters(), ids)

    logits_full, st_full = model(ids, state=None, return_last_states=True, last_only=False)
    logits_last, st_last = model(ids, state=None, return_last_states=True, last_only=True)
    mx.eval(logits_full, logits_last)

    assert logits_full.shape == (1, 10, 32)
    assert logits_last.shape == (1, 1, 32)
    np.testing.assert_allclose(np.array(logits_last), np.array(logits_full[:, -1:, :]), rtol=1e-5, atol=1e-5)
    for a, b in zip(st_full[0], st_last[0]):
        assert np.max(np.abs(np.array(a) - np.array(b))) == 0.0

    # Exercise xLSTMRunner.generate_next_token directly on this real tiny model
    runner = object.__new__(xLSTMRunner)
    runner.model = model
    runner.output_logit_soft_cap = 30.0
    runner.state = None

    # 1. temperature == 0.0 must pick exact argmax
    tok_greedy = runner.generate_next_token(ids, temperature=0.0)
    mx.eval(tok_greedy)
    expected_argmax = int(mx.argmax(logits_last[0, -1, :]).item())
    assert int(tok_greedy.item()) == expected_argmax

    # 2. temperature > 0 with top_k=3 must only sample from the top-3 logits
    runner.state = None
    top3_vals = mx.topk(logits_last[0, -1, :], k=3)
    kth = float(mx.min(top3_vals).item())
    eligible = set(int(i) for i in range(32) if float(logits_last[0, -1, i].item()) >= kth - 1e-6)
    mx.random.seed(123)
    for _ in range(10):
        runner.state = None
        tok = int(runner.generate_next_token(ids, temperature=0.8, top_k=3).item())
        assert tok in eligible

    # 3. opt-in top_p < 1.0 still works
    runner.state = None
    tok_p = int(runner.generate_next_token(ids, temperature=0.8, top_p=0.5).item())
    assert 0 <= tok_p < 32

    # 4. negative temperature raises ValueError
    runner.state = None
    with pytest.raises(ValueError):
        runner.generate_next_token(ids, temperature=-0.1)


def test_legacy_kernel_threadgroup_bounds_guard():
    """Legacy scalar wrappers must reject tile/chunk sizes that overflow fixed threadgroup arrays."""
    B, NH, DHQK, DHHV = 1, 1, 32, 32
    q, k, v, i_p, f_p = _make_inputs(B, NH, 128, DHQK, DHHV, mx.float32, seed=3)

    with pytest.raises(ValueError, match="<=64"):
        mlstm_chunkwise_recurrent_fw_C_metal(k, v, f_p, i_p, None, None, None, 1, 128, backend="legacy")

    with pytest.raises(ValueError, match="<=16"):
        mlstm_chunkwise_recurrent_fw_C_metal(
            k[:, :, :64, :], v[:, :, :64, :], f_p[:, :, :64], i_p[:, :, :64],
            None, None, None, 1, 64, siz_b_DHQK=32, backend="legacy"
        )

    cs, ns, ms = mlstm_chunkwise_recurrent_fw_C_metal(
        k[:, :, :64, :], v[:, :, :64, :], f_p[:, :, :64], i_p[:, :, :64],
        None, None, None, 1, 64, backend="simdgroup"
    )
    vecB = mx.zeros((B, NH, 1, 64), dtype=mx.float32)
    with pytest.raises(ValueError, match="<= ?16"):
        mlstm_chunkwise_parallel_fw_Hintra_metal(
            q[:, :, :64, :], k[:, :, :64, :], v[:, :, :64, :],
            cs, ns, ms, i_p[:, :, :64].reshape(B, NH, 1, 64), vecB,
            1, 64, DHQK ** -0.5, siz_b_LQ=32, backend="legacy"
        )


@pytest.mark.parametrize(
    "dtype,tol",
    [(mx.float32, 1e-5), (mx.float16, 5e-3), (mx.bfloat16, 5e-2)],
)
@pytest.mark.parametrize("nh,dh", [(4, 37), (8, 64), (8, 512), (4, 1536)])
def test_multihead_layernorm_parity_and_cancellation(dtype, tol, nh, dh):
    """Fused MultiHeadLayerNormCell matches canonical per-head LayerNorm across all 3 Metal paths."""
    rng = np.random.default_rng(7)
    B, S = 2, 5
    x_np = (3.5 + 0.6 * rng.standard_normal((B, S, nh, dh))).astype(np.float32)
    w_np = (1.0 + 0.2 * rng.standard_normal((nh * dh,))).astype(np.float32)

    for use_weight in (True, False):
        cell = MultiHeadLayerNormCell(
            num_heads=nh,
            head_dim=dh,
            eps=1e-6,
            force_float32_reductions=True,
            use_weight=use_weight,
            param_dtype=dtype,
        )
        if use_weight:
            cell.weight = mx.array(w_np, dtype=dtype)

        x_bm = mx.array(x_np, dtype=dtype)
        x_hm = mx.array(x_np.transpose(0, 2, 1, 3), dtype=dtype)
        y_bm = cell(x_bm, head_major=False)
        y_hm = cell(x_hm, head_major=True)
        mx.eval(y_bm, y_hm)

        ref = canonical_multihead_layernorm(
            np.array(x_bm.astype(mx.float32)),
            1e-6,
            np.array(cell.weight.astype(mx.float32)) if use_weight else None,
        )
        y_bm_np = np.array(y_bm.astype(mx.float32))
        y_hm_np = np.array(y_hm.astype(mx.float32))
        assert np.array_equal(y_bm_np, y_hm_np), "head_major=True/False must be bit-identical"
        assert float(np.max(np.abs(y_bm_np - ref))) < tol

    # Constant head must center to exact 0.0 (two-pass centered variance, zero cancellation)
    if dtype == mx.float32 and dh == 512:
        cell = MultiHeadLayerNormCell(num_heads=nh, head_dim=dh, eps=1e-6)
        x_const = mx.full((1, nh, 4, dh), 1000.0, dtype=mx.float32)
        y_const = cell(x_const, head_major=True)
        mx.eval(y_const)
        assert float(np.max(np.abs(np.array(y_const)))) == 0.0


def test_full_mlstm_block_vs_hf_transformers():
    """Full mLSTMBlock matches HuggingFace xLSTMBlock on unaligned prefill, S=1 decode, and distinct norm_eps."""
    torch = pytest.importorskip("torch")
    xlstm_cfg_mod = pytest.importorskip("transformers.models.xlstm.configuration_xlstm")
    xlstm_mod = pytest.importorskip("transformers.models.xlstm.modeling_xlstm")
    xLSTMConfig = xlstm_cfg_mod.xLSTMConfig
    xLSTMBlock = xlstm_mod.xLSTMBlock

    rng = np.random.default_rng(42)
    B, S, D, NH = 1, 100, 512, 4
    mapping = {
        "norm_mlstm.weight": "norm_mlstm.weight",
        "mlstm_layer.q.weight": "mlstm_cell.projection_cell.q_proj.weight",
        "mlstm_layer.k.weight": "mlstm_cell.projection_cell.k_proj.weight",
        "mlstm_layer.v.weight": "mlstm_cell.projection_cell.v_proj.weight",
        "mlstm_layer.igate_preact.weight": "mlstm_cell.projection_cell.igate_proj.weight",
        "mlstm_layer.igate_preact.bias": "mlstm_cell.projection_cell.igate_proj.bias",
        "mlstm_layer.fgate_preact.weight": "mlstm_cell.projection_cell.fgate_proj.weight",
        "mlstm_layer.fgate_preact.bias": "mlstm_cell.projection_cell.fgate_proj.bias",
        "mlstm_layer.ogate_preact.weight": "mlstm_cell.output_cell.ogate_proj.weight",
        "mlstm_layer.multihead_norm.weight": "mlstm_cell.output_cell.norm.weight",
        "mlstm_layer.out_proj.weight": "mlstm_cell.output_cell.out_proj.weight",
        "norm_ffn.weight": "norm_ffn.weight",
        "ffn.proj_up_gate.weight": "ffn_proj_up_gate.weight",
        "ffn.proj_up.weight": "ffn_proj_up.weight",
        "ffn.proj_down.weight": "ffn_proj_down.weight",
    }

    for norm_eps, eps, seq_len in [(1e-6, 1e-6, S), (1e-2, 1e-6, 12)]:
        hf_cfg = xLSTMConfig(
            vocab_size=128,
            hidden_size=D,
            embedding_dim=D,
            num_heads=NH,
            num_blocks=1,
            qk_dim_factor=0.5,
            v_dim_factor=1.0,
            ffn_proj_factor=2.6667,
            ffn_round_up_to_multiple_of=64,
            gate_soft_cap=15.0,
            norm_eps=norm_eps,
            eps=eps,
            use_bias=False,
            chunk_size=64,
            chunkwise_kernel="chunkwise--native_autograd",
            sequence_kernel="native_sequence__native",
            step_kernel="native",
            mode="inference",
            return_last_states=True,
        )
        hf_block = xLSTMBlock(hf_cfg).eval()
        with torch.no_grad():
            hf_block.mlstm_layer.multihead_norm.weight.copy_(
                torch.from_numpy((1.0 + 0.3 * rng.standard_normal((D,))).astype(np.float32))
            )
            hf_block.mlstm_layer.igate_preact.bias.copy_(
                torch.from_numpy(rng.uniform(-3.0, 1.0, size=(NH,)).astype(np.float32))
            )
            hf_block.mlstm_layer.fgate_preact.bias.copy_(
                torch.from_numpy(rng.uniform(1.0, 5.0, size=(NH,)).astype(np.float32))
            )

        mlx_block = mLSTMBlock(
            block_index=0,
            embedding_dim=D,
            num_heads=NH,
            qk_dim_factor=0.5,
            v_dim_factor=1.0,
            gate_soft_cap=15.0,
            ffn_proj_factor=2.6667,
            ffn_round_up_to_multiple_of=64,
            chunk_size=64,
            norm_eps=norm_eps,
            eps=eps,
            use_bias=False,
            compute_dtype=mx.float32,
            state_dtype=mx.float32,
        )
        hf_sd = hf_block.state_dict()
        mlx_block.load_weights(
            [(mlx_k, mx.array(hf_sd[hf_k].detach().cpu().numpy(), dtype=mx.float32)) for hf_k, mlx_k in mapping.items()],
            strict=False,
        )

        # Strongly biased mean (+2.5) so uncentered RMSNorm would diverge massively
        x_np = (2.5 + 0.3 * rng.standard_normal((B, seq_len, D))).astype(np.float32)
        with torch.no_grad():
            y_hf, (c_hf, n_hf, m_hf) = hf_block(torch.from_numpy(x_np))
        y_mlx, (c_mlx, n_mlx, m_mlx) = mlx_block(mx.array(x_np))
        mx.eval(y_mlx, c_mlx, n_mlx, m_mlx)

        assert float(np.max(np.abs(np.array(y_mlx) - y_hf.numpy()))) < 1e-4
        assert float(np.max(np.abs(np.array(c_mlx) - c_hf.numpy()))) < 1e-4
        assert float(np.max(np.abs(np.array(n_mlx) - n_hf.numpy()))) < 1e-4
        assert float(np.max(np.abs(np.array(m_mlx).reshape(-1) - m_hf.reshape(-1).numpy()))) < 1e-4

        if seq_len == S:
            x1_np = (2.5 + 0.3 * rng.standard_normal((B, 1, D))).astype(np.float32)
            with torch.no_grad():
                y1_hf, st1_hf = hf_block(torch.from_numpy(x1_np), state=(c_hf, n_hf, m_hf))
            y1_mlx, st1_mlx = mlx_block(mx.array(x1_np), state=(c_mlx, n_mlx, m_mlx))
            mx.eval(y1_mlx, *st1_mlx)
            assert float(np.max(np.abs(np.array(y1_mlx) - y1_hf.numpy()))) < 1e-4
            assert float(np.max(np.abs(np.array(st1_mlx[0]) - st1_hf[0].numpy()))) < 1e-4
            assert float(np.max(np.abs(np.array(st1_mlx[1]) - st1_hf[1].numpy()))) < 1e-4
            assert float(np.max(np.abs(np.array(st1_mlx[2]).reshape(-1) - st1_hf[2].reshape(-1).numpy()))) < 1e-4


def test_wired_xlstm_max_inference_chunksize_parity(tmp_path):
    """Streaming blocks by max_inference_chunksize matches single-shot forward exactly."""
    index = {
        "weight_map": {
            "backbone.embeddings.weight": "model.safetensors",
            "backbone.blocks.0.mlstm_layer.q.weight": "model.safetensors",
            "backbone.blocks.0.ffn.proj_up.weight": "model.safetensors",
            "backbone.blocks.0.norm_mlstm.weight": "model.safetensors",
            "backbone.blocks.0.norm_ffn.weight": "model.safetensors",
            "backbone.out_norm.weight": "model.safetensors",
            "lm_head.weight": "model.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    cfg = {
        "vocab_size": 32,
        "embedding_dim": 64,
        "num_heads": 2,
        "num_blocks": 1,
        "qk_dim_factor": 0.5,
        "v_dim_factor": 1.0,
        "chunk_size": 16,
        "eps": 1e-6,
        "norm_eps": 1e-6,
        "gate_soft_cap": 15.0,
        "output_logit_soft_cap": 30.0,
        "ffn_proj_factor": 2.0,
        "ffn_round_up_to_multiple_of": 32,
        "mode": "inference",
        "max_inference_chunksize": 0,
    }
    mx.random.seed(99)
    wiring = AutoWiring(str(tmp_path), config=cfg)
    model = WiredxLSTM(wiring=wiring, load_weights=False, compute_dtype=mx.float32, state_dtype=mx.float32)
    ids = mx.array([[(i * 7 + 3) % 32 for i in range(40)]], dtype=mx.int32)
    mx.eval(model.parameters(), ids)

    logits_un, st_un = model(ids, return_last_states=True, last_only=False)
    logits_un_last, _ = model(ids, return_last_states=True, last_only=True)
    mx.eval(logits_un, logits_un_last, *st_un[0])

    model.config["max_inference_chunksize"] = 16
    logits_ch, st_ch = model(ids, return_last_states=True, last_only=False)
    logits_ch_last, st_ch_last = model(ids, return_last_states=True, last_only=True)
    mx.eval(logits_ch, logits_ch_last, *st_ch[0], *st_ch_last[0])

    np.testing.assert_allclose(np.array(logits_ch), np.array(logits_un), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(logits_ch_last), np.array(logits_un_last), rtol=1e-5, atol=1e-5)
    for a, b, c in zip(st_un[0], st_ch[0], st_ch_last[0]):
        np.testing.assert_allclose(np.array(b), np.array(a), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.array(c), np.array(a), rtol=1e-5, atol=1e-5)


def test_torch_native_mlstm_block_mps_vs_hf_and_dim_rounding():
    """torch_native mLSTMBlock (MPS Metal extensions) and mlx_jit both round total qk/v dim and match HF xLSTMBlock."""
    torch = pytest.importorskip("torch")
    xlstm_cfg_mod = pytest.importorskip("transformers.models.xlstm.configuration_xlstm")
    xlstm_mod = pytest.importorskip("transformers.models.xlstm.modeling_xlstm")
    from xlstm_metal.torch_native.blocks.mlstm.mlstm_block import mLSTMBlock as TorchMLSTMBlock

    # D=256, NH=4, qk_dim_factor=0.5 => total qk_dim=128 => qk_dim_per_head=32 (NOT rounded up to 64 per head!)
    mlx_small = mLSTMBlock(block_index=0, embedding_dim=256, num_heads=4, qk_dim_factor=0.5, v_dim_factor=1.0)
    tn_blk = TorchMLSTMBlock(
        block_index=0,
        embedding_dim=256,
        num_heads=4,
        qk_dim_factor=0.5,
        v_dim_factor=1.0,
        gate_soft_cap=15.0,
        ffn_proj_factor=2.0,
        ffn_round_up_to_multiple_of=64,
        chunk_size=16,
        norm_eps=1e-2,
        eps=1e-6,
        use_bias=False,
    ).eval()
    assert mlx_small.qk_dim_per_head == 32 and mlx_small.v_dim_per_head == 64
    assert tn_blk.qk_dim_per_head == 32 and tn_blk.v_dim_per_head == 64

    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    hf_cfg = xlstm_cfg_mod.xLSTMConfig(
        vocab_size=64,
        hidden_size=256,
        embedding_dim=256,
        num_heads=4,
        num_blocks=1,
        qk_dim_factor=0.5,
        v_dim_factor=1.0,
        ffn_proj_factor=2.0,
        ffn_round_up_to_multiple_of=64,
        gate_soft_cap=15.0,
        norm_eps=1e-2,
        eps=1e-6,
        use_bias=False,
        chunk_size=16,
        chunkwise_kernel="chunkwise--native_autograd",
        sequence_kernel="native_sequence__native",
        step_kernel="native",
        mode="inference",
        return_last_states=True,
    )
    hf_blk = xlstm_mod.xLSTMBlock(hf_cfg).eval()
    mapping = {
        "norm_mlstm.weight": "norm_mlstm.weight",
        "mlstm_layer.q.weight": "mlstm_cell.projection_cell.q_proj.weight",
        "mlstm_layer.k.weight": "mlstm_cell.projection_cell.k_proj.weight",
        "mlstm_layer.v.weight": "mlstm_cell.projection_cell.v_proj.weight",
        "mlstm_layer.igate_preact.weight": "mlstm_cell.projection_cell.igate_proj.weight",
        "mlstm_layer.igate_preact.bias": "mlstm_cell.projection_cell.igate_proj.bias",
        "mlstm_layer.fgate_preact.weight": "mlstm_cell.projection_cell.fgate_proj.weight",
        "mlstm_layer.fgate_preact.bias": "mlstm_cell.projection_cell.fgate_proj.bias",
        "mlstm_layer.ogate_preact.weight": "mlstm_cell.output_cell.ogate_proj.weight",
        "mlstm_layer.multihead_norm.weight": "mlstm_cell.output_cell.norm.weight",
        "mlstm_layer.out_proj.weight": "mlstm_cell.output_cell.out_proj.weight",
        "norm_ffn.weight": "norm_ffn.weight",
        "ffn.proj_up_gate.weight": "ffn_proj_up_gate.weight",
        "ffn.proj_up.weight": "ffn_proj_up.weight",
        "ffn.proj_down.weight": "ffn_proj_down.weight",
    }
    tn_blk.load_state_dict({dst: hf_blk.state_dict()[src].clone() for src, dst in mapping.items()}, strict=True)
    tn_blk = tn_blk.to("mps")

    rng = np.random.default_rng(7)
    x_cpu = torch.from_numpy((2.5 + 0.3 * rng.standard_normal((1, 16, 256))).astype(np.float32))
    with torch.no_grad():
        y_hf, (c_hf, n_hf, m_hf) = hf_blk(x_cpu)
        y_tn, (c_tn, n_tn, m_tn) = tn_blk(x_cpu.to("mps"))

    assert float((y_tn.cpu() - y_hf).abs().max().item()) < 1e-4
    assert float((c_tn.cpu() - c_hf).abs().max().item()) < 1e-4
    assert float((n_tn.cpu() - n_hf).abs().max().item()) < 1e-4
    assert float((m_tn.cpu().reshape(-1) - m_hf.reshape(-1)).abs().max().item()) < 1e-4
