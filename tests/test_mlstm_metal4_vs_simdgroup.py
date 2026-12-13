"""Strict numerical parity tests for Metal 4 (MPP), simdgroup_matrix, fused recurrent loop, RMSNorm, and SoftCap."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from tests.parity.canonical_reference import (
    canonical_mlstm_recurrent_sequence,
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
)
from xlstm_metal.mlx_jit.blocks.rms_norm import MultiHeadRMSNormCell, RMSNormCell
from xlstm_metal.mlx_jit.blocks.soft_cap.softcap import SoftCapCell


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
def test_unaligned_sequence_chunkwise_plus_recurrent_tail(backend):
    """Test S=100, L=64 where mLSTMParallelKernelCell pads/unpads and mLSTMNeuron splits chunk+tail."""
    B, NH, S, DHQK, DHHV, L = 1, 4, 100, 64, 128, 64
    q, k, v, i_p, f_p = _make_inputs(B, NH, S, DHQK, DHHV, mx.float32, seed=7, gate_scale=2.0)
    h_ref, (c_ref, n_ref, m_ref) = canonical_mlstm_recurrent_sequence(
        np.array(q), np.array(k), np.array(v), np.array(i_p), np.array(f_p), eps=1e-6
    )

    # 1. Padded mLSTMParallelKernelCell on S=100
    par = mLSTMParallelKernelCell(NH, DHQK, DHHV, chunk_size=L, kernel_backend=backend)
    h_par, (c_par, n_par, m_par) = par(q, k, v, i_p, f_p)
    mx.eval(h_par)
    assert h_par.shape == (B, NH, S, DHHV)
    np.testing.assert_allclose(np.array(h_par), h_ref, rtol=1e-4, atol=1e-4)

    # 2. Hybrid chunk (0..64) + fused Metal recurrent tail (64..100) like mLSTMNeuron
    rec = mLSTMRecurrentKernelCell(NH, DHQK, DHHV, backend="metal")
    h1, st1 = par(q[:, :, :64, :], k[:, :, :64, :], v[:, :, :64, :], i_p[:, :, :64], f_p[:, :, :64], None)
    h2, (c2, n2, m2) = rec(q[:, :, 64:, :], k[:, :, 64:, :], v[:, :, 64:, :], i_p[:, :, 64:], f_p[:, :, 64:], st1)
    h_hyb = mx.concatenate([h1, h2], axis=2)
    mx.eval(h_hyb, c2, n2, m2)
    np.testing.assert_allclose(np.array(h_hyb), h_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(c2), c_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(n2), n_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(m2), m_ref.squeeze(-1), rtol=1e-5, atol=1e-5)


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
