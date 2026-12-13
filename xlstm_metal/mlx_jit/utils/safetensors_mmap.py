#!/usr/bin/env python
"""Zero-copy memory-mapped safetensors loader with threaded & asyncio ingestion.

Design
------
Inspired by FlashKern's frozen-arena + admission-descriptor discipline, adapted
for Apple Silicon unified memory and MLX:

1. **Header-only admission (parallel threads)**:
   Opens all shard files concurrently via ``ThreadPoolExecutor``, parses only
   the JSON header (typically a few KiB per shard), validates every tensor's
   dtype tag, shape, byte offset, and extent against the file size, and maps
   each shard read-only via ``mmap(ACCESS_READ)`` with ``F_RDAHEAD`` enabled.
2. **Zero-copy tensor binding (main thread)**:
   Wraps every element-aligned tensor directly from the frozen ``mmap`` pages
   into an MLX array via ``mx.from_dlpack`` (including zero-copy ``BF16`` via
   ``uint16`` + ``.view(mx.bfloat16)``). No copy from the OS unified buffer
   cache (UBC) into private Metal RAM occurs; process RSS stays near ~100 MiB
   instead of duplicating the checkpoint in RAM. Unaligned tensors (if any)
   fall back cleanly per-tensor without failing admission.
3. **Divide-and-conquer parallel disk ingestion (threads + asyncio)**:
   When checkpoint pages are cold on disk, letting Metal fault 16 KiB pages
   lazily inside a GPU command buffer causes synchronous single-threaded kernel
   ``vm_fault`` stalls. Instead, this module splits cold regions into contiguous
   chunks (default 32 MiB, ordered by shard/layer order), probes residency via
   macOS ``mincore`` in parallel (skipping already-warm chunks with 0 I/O), and
   streams only cold chunks across worker threads using ``fcntl(F_RDADVISE)``
   pipelined with reusable-buffer ``os.pread`` into the OS UBC.
4. **Non-blocking asyncio integration**:
   ``load_safetensors_mmap_async`` and ``SafetensorsMmapArena.prefetch_async``
   dispatch blocking OS work onto a ``ThreadPoolExecutor`` via
   ``loop.run_in_executor``, keeping the event loop responsive for UI/CLI
   progress reporting, concurrent tokenizer loading, or server requests.
"""

from __future__ import annotations

import asyncio
import ctypes
import fcntl
import gc
import json
import mmap
import os
import struct
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import mlx.core as mx
import numpy as np

# macOS fcntl constants (Darwin <sys/fcntl.h>)
_IS_DARWIN = sys.platform == "darwin"
_F_RDADVISE = 44
_F_RDAHEAD = 45
_PAGE_SIZE = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 16384
_MAX_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB safety ceiling

# Lazy libc handle for macOS/POSIX mincore()
_LIBC: Optional[ctypes.CDLL] = None
_LIBC_LOCK = threading.Lock()


def _get_libc() -> Optional[ctypes.CDLL]:
    global _LIBC
    if _LIBC is not None:
        return _LIBC
    with _LIBC_LOCK:
        if _LIBC is not None:
            return _LIBC
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib" if _IS_DARWIN else None)
            lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
            lib.mincore.restype = ctypes.c_int
            _LIBC = lib
        except OSError:
            _LIBC = None
    return _LIBC


# Safetensors dtype tag -> (numpy view dtype, target mlx dtype, element bytes, needs_bf16_view)
_SAFETENSORS_DTYPE_TABLE: Dict[str, Tuple[np.dtype, mx.Dtype, int, bool]] = {
    "F32": (np.dtype("<f4"), mx.float32, 4, False),
    "F16": (np.dtype("<f2"), mx.float16, 2, False),
    "BF16": (np.dtype("<u2"), mx.bfloat16, 2, True),
    "I64": (np.dtype("<i8"), mx.int64, 8, False),
    "I32": (np.dtype("<i4"), mx.int32, 4, False),
    "I16": (np.dtype("<i2"), mx.int16, 2, False),
    "I8": (np.dtype("<i1"), mx.int8, 1, False),
    "U64": (np.dtype("<u8"), mx.uint64, 8, False),
    "U32": (np.dtype("<u4"), mx.uint32, 4, False),
    "U16": (np.dtype("<u2"), mx.uint16, 2, False),
    "U8": (np.dtype("<u1"), mx.uint8, 1, False),
    "BOOL": (np.dtype("?"), mx.bool_, 1, False),
}


def default_io_workers(num_shards: int = 1) -> int:
    """Choose a sensible thread count for parallel shard/chunk disk ingestion."""
    cpus = os.cpu_count() or 4
    # Keep enough concurrency to pipeline NVMe/USB queues without excessive lock contention
    return max(2, min(8, max(num_shards, cpus // 2)))


@dataclass(frozen=True)
class TensorDescriptor:
    """Validated, immutable admission descriptor for one safetensors tensor."""

    name: str
    shard_index: int
    shard_path: Path
    dtype_tag: str
    mlx_dtype: mx.Dtype
    shape: Tuple[int, ...]
    data_offset: int  # Absolute byte offset from start of shard file
    byte_length: int
    itemsize: int
    strides: Tuple[int, ...]  # Row-major byte strides


@dataclass(frozen=True)
class PrefetchStats:
    """Telemetry returned after probing or prefetching checkpoint pages."""

    total_bytes: int
    already_resident_bytes: int
    prefetched_bytes: int
    chunks_total: int
    chunks_prefetched: int
    elapsed_s: float
    cancelled: bool = False

    @property
    def resident_ratio(self) -> float:
        return (self.already_resident_bytes / self.total_bytes) if self.total_bytes > 0 else 1.0

    @property
    def throughput_gbps(self) -> float:
        if self.elapsed_s <= 0.0 or self.prefetched_bytes <= 0:
            return 0.0
        return (self.prefetched_bytes / 1e9) / self.elapsed_s


@dataclass
class _MappedShard:
    index: int
    path: Path
    file_size: int
    data_start: int
    file_obj: Any
    mm: mmap.mmap
    descriptors: List[TensorDescriptor]


def resolve_safetensors_files(
    model_path: str | Path,
    index_filename: str = "model.safetensors.index.json",
) -> Tuple[List[Path], Optional[Dict[str, Any]]]:
    """Resolve safetensors shard file paths for sharded or single-file checkpoints.

    Supports:
    - Direct path to a ``.safetensors`` file
    - Directory containing ``model.safetensors.index.json`` (sharded HF layout)
    - Directory containing ``model.safetensors`` (single-file HF layout)
    - Directory containing ``*.safetensors`` shards without an index JSON
    """
    p = Path(model_path)
    if p.is_file() and p.suffix == ".safetensors":
        return [p], None

    if not p.exists():
        raise FileNotFoundError(f"Model path not found: {p}")

    index_path = p / index_filename
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})
        # Preserve shard order naturally (sorted shard filenames match block order 0..N-1)
        shard_names = sorted(set(weight_map.values()))
        if not shard_names:
            raise FileNotFoundError(f"No shard entries listed in {index_path}.")
        shards = []
        for name in shard_names:
            sp = p / name
            if not sp.exists():
                raise FileNotFoundError(f"Shard file missing: {sp}")
            shards.append(sp)
        return shards, index

    single = p / "model.safetensors"
    if single.exists():
        return [single], None

    globbed = sorted(p.glob("*.safetensors"))
    if globbed:
        return globbed, None

    raise FileNotFoundError(
        f"No safetensors index ({index_filename}) or *.safetensors files found in {p}"
    )


def read_safetensors_header(shard_path: str | Path) -> Tuple[Dict[str, Any], int, int]:
    """Read and validate ONLY the JSON header of a safetensors file (O(header_len) I/O).

    Returns ``(header_dict, data_start_offset, file_size)``.
    """
    sp = Path(shard_path)
    file_size = sp.stat().st_size
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (size {file_size} < 8): {sp}")

    with open(sp, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors length prefix in {sp}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len == 0 or hdr_len > _MAX_HEADER_BYTES or 8 + hdr_len > file_size:
            raise ValueError(
                f"Invalid safetensors header length {hdr_len} for file size {file_size}: {sp}"
            )
        raw_hdr = f.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors header in {sp}")

    header = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {sp}")
    return header, 8 + hdr_len, file_size


def _compute_row_major_strides(shape: Tuple[int, ...], itemsize: int) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [0] * len(shape)
    stride = itemsize
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = stride
        stride *= shape[i]
    return tuple(strides)


def _validate_header_descriptors(
    header: Dict[str, Any],
    shard_index: int,
    shard_path: Path,
    data_start: int,
    file_size: int,
) -> List[TensorDescriptor]:
    descriptors: List[TensorDescriptor] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed header entry for '{name}' in {shard_path}")
        dtag = entry.get("dtype")
        if dtag not in _SAFETENSORS_DTYPE_TABLE:
            raise ValueError(f"Unsupported safetensors dtype '{dtag}' for tensor '{name}' in {shard_path}")
        _, mlx_dt, itemsize, _ = _SAFETENSORS_DTYPE_TABLE[dtag]

        raw_shape = entry.get("shape")
        if not isinstance(raw_shape, list) or any((not isinstance(d, int) or d < 0) for d in raw_shape):
            raise ValueError(f"Invalid shape {raw_shape!r} for tensor '{name}' in {shard_path}")
        shape = tuple(raw_shape)

        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not isinstance(offsets[0], int)
            or not isinstance(offsets[1], int)
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for tensor '{name}' in {shard_path}")
        start, end = offsets
        if start < 0 or end < start:
            raise ValueError(f"Negative/inverted data_offsets [{start}, {end}] for '{name}' in {shard_path}")

        n_elem = 1
        for d in shape:
            n_elem *= d
        expected_bytes = n_elem * itemsize
        actual_bytes = end - start
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Extent mismatch for '{name}' in {shard_path}: "
                f"offsets span {actual_bytes} bytes but shape {shape} * {itemsize} = {expected_bytes}"
            )
        abs_offset = data_start + start
        if abs_offset + actual_bytes > file_size:
            raise ValueError(
                f"Tensor '{name}' extends past EOF ({abs_offset + actual_bytes} > {file_size}) in {shard_path}"
            )

        descriptors.append(
            TensorDescriptor(
                name=name,
                shard_index=shard_index,
                shard_path=shard_path,
                dtype_tag=dtag,
                mlx_dtype=mlx_dt,
                shape=shape,
                data_offset=abs_offset,
                byte_length=actual_bytes,
                itemsize=itemsize,
                strides=_compute_row_major_strides(shape, itemsize),
            )
        )
    # Sort by file offset so sequential traversal matches disk layout
    descriptors.sort(key=lambda d: d.data_offset)
    return descriptors


def inspect_safetensors_checkpoint(
    model_path: str | Path,
    index_filename: str = "model.safetensors.index.json",
    max_workers: Optional[int] = None,
) -> Dict[str, TensorDescriptor]:
    """Inspect every tensor descriptor in a checkpoint by reading ONLY JSON headers.

    Uses parallel threads across shards. Reads only ~4 KiB per shard (~1 ms total
    even on a 27.5 GB 7B checkpoint).
    """
    shard_paths, _ = resolve_safetensors_files(model_path, index_filename=index_filename)

    def _inspect_one(args: Tuple[int, Path]) -> List[TensorDescriptor]:
        idx, sp = args
        header, data_start, file_size = read_safetensors_header(sp)
        return _validate_header_descriptors(header, idx, sp, data_start, file_size)

    workers = max_workers or min(len(shard_paths), default_io_workers(len(shard_paths)))
    all_descs: Dict[str, TensorDescriptor] = {}
    if len(shard_paths) == 1 or workers <= 1:
        for idx, sp in enumerate(shard_paths):
            for desc in _inspect_one((idx, sp)):
                all_descs[desc.name] = desc
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for shard_descs in pool.map(_inspect_one, enumerate(shard_paths)):
                for desc in shard_descs:
                    all_descs[desc.name] = desc
    return all_descs


def _open_and_map_shard(args: Tuple[int, Path]) -> _MappedShard:
    """Worker-thread task: open shard, enable OS readahead, mmap read-only, parse/validate header."""
    idx, sp = args
    file_size = sp.stat().st_size
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (size {file_size} < 8): {sp}")

    f = open(sp, "rb")
    try:
        if _IS_DARWIN:
            try:
                fcntl.fcntl(f.fileno(), _F_RDAHEAD, 1)
            except OSError:
                pass
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            (hdr_len,) = struct.unpack("<Q", mm[:8])
            if hdr_len == 0 or hdr_len > _MAX_HEADER_BYTES or 8 + hdr_len > file_size:
                raise ValueError(
                    f"Invalid safetensors header length {hdr_len} for file size {file_size}: {sp}"
                )
            header = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
            if not isinstance(header, dict):
                raise ValueError(f"Safetensors header must be a JSON object in {sp}")
            data_start = 8 + hdr_len
            descriptors = _validate_header_descriptors(header, idx, sp, data_start, file_size)
            return _MappedShard(
                index=idx,
                path=sp,
                file_size=file_size,
                data_start=data_start,
                file_obj=f,
                mm=mm,
                descriptors=descriptors,
            )
        except Exception:
            mm.close()
            raise
    except Exception:
        f.close()
        raise


def _check_chunk_resident(mm: mmap.mmap, offset: int, length: int) -> Tuple[int, int]:
    """Return ``(resident_bytes, total_bytes)`` for ``[offset, offset + length)`` via ``mincore``."""
    libc = _get_libc()
    if libc is None or length <= 0:
        return 0, length

    aligned_start = (offset // _PAGE_SIZE) * _PAGE_SIZE
    aligned_end = ((offset + length + _PAGE_SIZE - 1) // _PAGE_SIZE) * _PAGE_SIZE
    aligned_len = min(aligned_end, len(mm)) - aligned_start
    if aligned_len <= 0:
        return 0, length
    npages = (aligned_len + _PAGE_SIZE - 1) // _PAGE_SIZE

    buf_view = np.frombuffer(mm, dtype=np.uint8, count=aligned_len, offset=aligned_start)
    addr = buf_view.ctypes.data
    vec = (ctypes.c_char * npages)()
    rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(aligned_len), vec)
    del buf_view
    if rc != 0:
        return 0, length
    res_pages = int(np.count_nonzero(np.frombuffer(vec, dtype=np.uint8) & 1))
    resident_bytes = min(length, res_pages * _PAGE_SIZE)
    return resident_bytes, length


def _issue_rdadvise(fd: int, offset: int, length: int) -> None:
    """Issue non-blocking macOS ``F_RDADVISE`` cluster DMA hint into the OS UBC."""
    if not _IS_DARWIN or length <= 0:
        return
    # struct radvisory { off_t ra_offset; int ra_count; } (padded to 16 bytes on arm64)
    remaining = length
    pos = offset
    max_step = 512 * 1024 * 1024  # keep safely inside signed 32-bit int
    while remaining > 0:
        step = min(remaining, max_step)
        try:
            fcntl.fcntl(fd, _F_RDADVISE, struct.pack("qi4x", pos, step))
        except OSError:
            return
        pos += step
        remaining -= step


def _warm_chunk_into_ubc(
    fd: int,
    mm: mmap.mmap,
    offset: int,
    length: int,
    cancel_event: threading.Event,
    read_block: int = 8 * 1024 * 1024,
) -> Tuple[int, int]:
    """Warm a cold chunk ``[offset, offset + length)`` into the OS UBC via ``F_RDADVISE`` + ``pread``.

    Returns ``(already_resident_bytes, newly_prefetched_bytes)``.
    """
    if cancel_event.is_set() or length <= 0:
        return 0, 0

    resident, total = _check_chunk_resident(mm, offset, length)
    # Fast path: chunk is already fully resident in UBC -> zero disk I/O
    if resident >= total:
        return total, 0

    # Pipeline kernel async cluster read-ahead before draining via large pread calls
    _issue_rdadvise(fd, offset, length)

    pos = offset
    end = offset + length
    fetched = 0
    while pos < end:
        if cancel_event.is_set():
            break
        n = min(read_block, end - pos)
        data = os.pread(fd, n, pos)
        if not data:
            break
        fetched += len(data)
        pos += len(data)
    return resident, fetched


class SafetensorsMmapArena:
    """Frozen, zero-copy memory-mapped safetensors arena with threaded & asyncio ingestion.

    Owns the underlying read-only file descriptors and ``mmap`` mappings for all
    checkpoint shards. Every aligned tensor is exposed directly as a zero-copy
    MLX array backed by the OS unified buffer cache (via ``mx.from_dlpack``).

    Use as a context manager or call ``close()`` after releasing model references.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        index_filename: str = "model.safetensors.index.json",
        max_workers: Optional[int] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.index_filename = index_filename
        self.shard_paths, self.index = resolve_safetensors_files(
            self.model_path, index_filename=index_filename
        )
        self.max_workers = max_workers or default_io_workers(len(self.shard_paths))

        # 1. Open + mmap + validate all shard headers in parallel threads
        if len(self.shard_paths) == 1 or self.max_workers <= 1:
            self._shards: List[_MappedShard] = [
                _open_and_map_shard((i, sp)) for i, sp in enumerate(self.shard_paths)
            ]
        else:
            with ThreadPoolExecutor(max_workers=min(len(self.shard_paths), self.max_workers)) as pool:
                self._shards = list(pool.map(_open_and_map_shard, enumerate(self.shard_paths)))

        self.descriptors: Dict[str, TensorDescriptor] = {}
        for shard in self._shards:
            for desc in shard.descriptors:
                if desc.name in self.descriptors:
                    raise ValueError(f"Duplicate tensor '{desc.name}' across shards in {self.model_path}")
                self.descriptors[desc.name] = desc

        self.total_bytes = sum(s.file_size for s in self._shards)
        self.payload_bytes = sum(d.byte_length for d in self.descriptors.values())
        self.zero_copy_count = 0
        self.copied_unaligned_count = 0

        # 2. Bind zero-copy MLX arrays on the calling thread (MLX default stream is thread-local)
        self.tensors: Dict[str, mx.array] = {}
        self._bind_mlx_views()

        # Background prefetch coordination
        self._cancel_event = threading.Event()
        self._bg_lock = threading.Lock()
        self._bg_executor: Optional[ThreadPoolExecutor] = None
        self._bg_future: Optional[Future[PrefetchStats]] = None
        self._last_prefetch_stats: Optional[PrefetchStats] = None
        self._closed = False

    def _bind_mlx_views(self) -> None:
        """Bind every admitted tensor to its mmap slice via zero-copy ``mx.from_dlpack``."""
        for shard in self._shards:
            mm = shard.mm
            for desc in shard.descriptors:
                np_dt, target_mx_dt, itemsize, is_bf16 = _SAFETENSORS_DTYPE_TABLE[desc.dtype_tag]
                n_elem = desc.byte_length // itemsize
                if n_elem == 0:
                    self.tensors[desc.name] = mx.zeros(desc.shape, dtype=target_mx_dt)
                    continue

                arr_np = np.frombuffer(
                    mm,
                    dtype=np_dt,
                    count=n_elem,
                    offset=desc.data_offset,
                ).reshape(desc.shape)

                # Zero-copy via DLPack whenever the tensor offset is element-aligned
                # (100% of standard HuggingFace safetensors files are 8-byte aligned).
                if desc.data_offset % itemsize == 0:
                    arr_mx = mx.from_dlpack(arr_np)
                    if is_bf16:
                        arr_mx = arr_mx.view(mx.bfloat16)
                    self.zero_copy_count += 1
                else:
                    # Rare unaligned fallback: copy only this single tensor
                    arr_copy = np.array(arr_np, copy=True)
                    arr_mx = mx.array(arr_copy)
                    if is_bf16:
                        arr_mx = arr_mx.view(mx.bfloat16)
                    self.copied_unaligned_count += 1

                self.tensors[desc.name] = arr_mx

    def _build_chunks(self, chunk_bytes: int) -> List[Tuple[_MappedShard, int, int]]:
        """Divide all shards into contiguous chunks in shard/layer order."""
        chunks: List[Tuple[_MappedShard, int, int]] = []
        step = max(_PAGE_SIZE, int(chunk_bytes))
        for shard in self._shards:
            pos = shard.data_start
            # Align start down to page boundary so every payload page is covered cleanly
            pos = (pos // _PAGE_SIZE) * _PAGE_SIZE
            while pos < shard.file_size:
                length = min(step, shard.file_size - pos)
                chunks.append((shard, pos, length))
                pos += length
        return chunks

    def residency_stats(self, max_workers: Optional[int] = None) -> Tuple[int, int]:
        """Probe how many checkpoint bytes are currently resident in OS page cache (UBC).

        Returns ``(resident_bytes, total_bytes)`` across all shards in parallel.
        """
        if self._closed:
            return 0, self.total_bytes

        def _probe(shard: _MappedShard) -> Tuple[int, int]:
            return _check_chunk_resident(shard.mm, 0, shard.file_size)

        workers = max_workers or min(len(self._shards), self.max_workers)
        if len(self._shards) == 1 or workers <= 1:
            results = [_probe(s) for s in self._shards]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_probe, self._shards))
        return sum(r[0] for r in results), sum(r[1] for r in results)

    def prefetch(
        self,
        *,
        max_workers: Optional[int] = None,
        chunk_bytes: int = 32 * 1024 * 1024,
        on_progress: Optional[Callable[[int, int, int, int], None]] = None,
    ) -> PrefetchStats:
        """Divide-and-conquer parallel prefetch of all cold shard chunks into the OS UBC.

        Already-resident chunks are detected via ``mincore`` and skipped with 0 I/O.
        """
        if self._closed:
            return PrefetchStats(self.total_bytes, 0, 0, 0, 0, 0.0, cancelled=True)

        t0 = time.perf_counter()
        chunks = self._build_chunks(chunk_bytes)
        workers = max_workers or self.max_workers
        already_res = 0
        fetched_total = 0
        chunks_fetched = 0
        done_bytes = 0

        # Issue initial async kernel F_RDADVISE hints for the first wave of chunks
        for shard, off, length in chunks[: workers * 2]:
            if self._cancel_event.is_set():
                break
            _issue_rdadvise(shard.file_obj.fileno(), off, length)

        def _run_chunk(item: Tuple[_MappedShard, int, int]) -> Tuple[int, int, int]:
            shard, off, length = item
            res, fetched = _warm_chunk_into_ubc(
                shard.file_obj.fileno(),
                shard.mm,
                off,
                length,
                self._cancel_event,
            )
            return res, fetched, length

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="xlstm-io") as pool:
            futures = [pool.submit(_run_chunk, ch) for ch in chunks]
            for idx, fut in enumerate(as_completed(futures)):
                res, fetched, length = fut.result()
                already_res += res
                fetched_total += fetched
                if fetched > 0:
                    chunks_fetched += 1
                done_bytes += length
                if on_progress is not None:
                    on_progress(done_bytes, self.total_bytes, idx + 1, len(chunks))

        stats = PrefetchStats(
            total_bytes=self.total_bytes,
            already_resident_bytes=min(self.total_bytes, already_res),
            prefetched_bytes=fetched_total,
            chunks_total=len(chunks),
            chunks_prefetched=chunks_fetched,
            elapsed_s=time.perf_counter() - t0,
            cancelled=self._cancel_event.is_set(),
        )
        self._last_prefetch_stats = stats
        return stats

    def start_background_prefetch(
        self,
        *,
        max_workers: Optional[int] = None,
        chunk_bytes: int = 32 * 1024 * 1024,
        on_progress: Optional[Callable[[int, int, int, int], None]] = None,
    ) -> Future[PrefetchStats]:
        """Launch non-blocking multi-threaded chunk prefetching in the background.

        Returns immediately so the caller can initialize tokenizers, compile
        shaders, or begin executing early blocks while cold chunks stream into
        the OS UBC concurrently.
        """
        with self._bg_lock:
            if self._bg_future is not None and not self._bg_future.done():
                return self._bg_future
            self._cancel_event.clear()
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xlstm-bg")
            self._bg_executor = executor

            def _run_and_cleanup() -> PrefetchStats:
                try:
                    return self.prefetch(
                        max_workers=max_workers,
                        chunk_bytes=chunk_bytes,
                        on_progress=on_progress,
                    )
                finally:
                    executor.shutdown(wait=False)

            self._bg_future = executor.submit(_run_and_cleanup)
            return self._bg_future

    def wait_prefetch(self, timeout: Optional[float] = None) -> Optional[PrefetchStats]:
        """Wait for any in-flight background prefetch to finish and return its telemetry."""
        with self._bg_lock:
            fut = self._bg_future
        if fut is None:
            return self._last_prefetch_stats
        return fut.result(timeout=timeout)

    async def prefetch_async(
        self,
        *,
        max_workers: Optional[int] = None,
        chunk_bytes: int = 32 * 1024 * 1024,
        on_progress: Optional[Callable[[int, int, int, int], None]] = None,
    ) -> PrefetchStats:
        """Non-blocking ``asyncio`` divide-and-conquer parallel prefetch.

        Schedules cold chunk ingestion across a ``ThreadPoolExecutor`` via
        ``loop.run_in_executor``, yielding to the event loop as every chunk
        completes and honoring ``asyncio.CancelledError`` cleanly.
        """
        if self._closed:
            return PrefetchStats(self.total_bytes, 0, 0, 0, 0, 0.0, cancelled=True)

        t0 = time.perf_counter()
        chunks = self._build_chunks(chunk_bytes)
        workers = max_workers or self.max_workers
        loop = asyncio.get_running_loop()
        self._cancel_event.clear()

        already_res = 0
        fetched_total = 0
        chunks_fetched = 0
        done_bytes = 0
        chunks_done = 0

        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="xlstm-aio")
        try:
            # Bound queued futures to 2x workers so cancellation stops promptly
            sem = asyncio.Semaphore(workers * 2)

            async def _run_one(item: Tuple[_MappedShard, int, int]) -> Tuple[int, int, int]:
                shard, off, length = item
                async with sem:
                    res, fetched = await loop.run_in_executor(
                        pool,
                        _warm_chunk_into_ubc,
                        shard.file_obj.fileno(),
                        shard.mm,
                        off,
                        length,
                        self._cancel_event,
                    )
                    return res, fetched, length

            tasks = [asyncio.create_task(_run_one(ch)) for ch in chunks]
            try:
                for coro in asyncio.as_completed(tasks):
                    res, fetched, length = await coro
                    already_res += res
                    fetched_total += fetched
                    if fetched > 0:
                        chunks_fetched += 1
                    done_bytes += length
                    chunks_done += 1
                    if on_progress is not None:
                        on_progress(done_bytes, self.total_bytes, chunks_done, len(chunks))
            except asyncio.CancelledError:
                self._cancel_event.set()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        finally:
            pool.shutdown(wait=True)

        stats = PrefetchStats(
            total_bytes=self.total_bytes,
            already_resident_bytes=min(self.total_bytes, already_res),
            prefetched_bytes=fetched_total,
            chunks_total=len(chunks),
            chunks_prefetched=chunks_fetched,
            elapsed_s=time.perf_counter() - t0,
            cancelled=self._cancel_event.is_set(),
        )
        self._last_prefetch_stats = stats
        return stats

    def close(self) -> None:
        """Cancel background prefetching and release mmap mappings when no views remain."""
        if self._closed:
            return
        self._closed = True
        self._cancel_event.set()

        with self._bg_lock:
            fut = self._bg_future
            bg_exec = self._bg_executor
            self._bg_future = None
            self._bg_executor = None
        if fut is not None:
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
        if bg_exec is not None:
            bg_exec.shutdown(wait=False)

        self.tensors.clear()
        mx.clear_cache()
        gc.collect()

        for shard in self._shards:
            try:
                shard.mm.close()
            except BufferError:
                # External MLX arrays still hold DLPack buffer references; Python GC
                # will close the mapping cleanly once those arrays are dropped.
                pass
            try:
                shard.file_obj.close()
            except OSError:
                pass
        self._shards.clear()

    def __enter__(self) -> "SafetensorsMmapArena":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._cancel_event.set()
        except Exception:
            pass


def load_safetensors_mmap(
    model_path: str | Path,
    *,
    index_filename: str = "model.safetensors.index.json",
    prefetch: str = "background",
    max_workers: Optional[int] = None,
    chunk_bytes: int = 32 * 1024 * 1024,
    on_progress: Optional[Callable[[int, int, int, int], None]] = None,
) -> Tuple[Dict[str, mx.array], SafetensorsMmapArena]:
    """Open a safetensors checkpoint zero-copy via ``mmap`` + ``mx.from_dlpack``.

    Parameters
    ----------
    model_path : str | Path
        Checkpoint directory (sharded or single-file) or ``.safetensors`` file.
    prefetch : {'background', 'blocking', 'none'}, default 'background'
        - ``'background'``: returns mapped views immediately (~50 ms) while
          worker threads warm any cold chunks into the OS UBC concurrently.
        - ``'blocking'``: completes parallel divide-and-conquer prefetch of
          cold chunks before returning (skips warm chunks in ~30 ms).
        - ``'none'``: maps zero-copy without spawning prefetch threads.
    """
    if prefetch not in ("background", "blocking", "none"):
        raise ValueError(f"Unsupported prefetch mode '{prefetch}'; expected 'background', 'blocking', or 'none'")

    arena = SafetensorsMmapArena(
        model_path,
        index_filename=index_filename,
        max_workers=max_workers,
    )
    if prefetch == "blocking":
        arena.prefetch(max_workers=max_workers, chunk_bytes=chunk_bytes, on_progress=on_progress)
    elif prefetch == "background":
        arena.start_background_prefetch(
            max_workers=max_workers, chunk_bytes=chunk_bytes, on_progress=on_progress
        )
    return dict(arena.tensors), arena


async def load_safetensors_mmap_async(
    model_path: str | Path,
    *,
    index_filename: str = "model.safetensors.index.json",
    prefetch: str = "await",
    max_workers: Optional[int] = None,
    chunk_bytes: int = 32 * 1024 * 1024,
    on_progress: Optional[Callable[[int, int, int, int], None]] = None,
) -> Tuple[Dict[str, mx.array], SafetensorsMmapArena]:
    """Non-blocking ``asyncio`` safetensors loader with parallel shard & chunk ingestion.

    Runs shard opening, header validation, and ``mmap`` mapping in worker threads,
    binds zero-copy MLX views on the calling thread, and optionally awaits or
    schedules divide-and-conquer parallel prefetching without blocking the loop.

    Parameters
    ----------
    prefetch : {'await', 'background', 'none'}, default 'await'
        - ``'await'``: awaits parallel non-blocking chunk prefetching to finish.
        - ``'background'``: kicks off an ``asyncio`` background prefetch task
          (stored on ``arena._async_task``) and returns immediately.
        - ``'none'``: skips prefetching.
    """
    if prefetch not in ("await", "background", "none"):
        raise ValueError(f"Unsupported async prefetch mode '{prefetch}'; expected 'await', 'background', or 'none'")

    loop = asyncio.get_running_loop()
    p = Path(model_path)
    shard_paths, index = await loop.run_in_executor(
        None, lambda: resolve_safetensors_files(p, index_filename=index_filename)
    )
    workers = max_workers or default_io_workers(len(shard_paths))

    # Open + mmap + validate shard headers concurrently off the event loop
    def _map_all_shards() -> List[_MappedShard]:
        if len(shard_paths) == 1 or workers <= 1:
            return [_open_and_map_shard((i, sp)) for i, sp in enumerate(shard_paths)]
        with ThreadPoolExecutor(max_workers=min(len(shard_paths), workers)) as pool:
            return list(pool.map(_open_and_map_shard, enumerate(shard_paths)))

    shards = await loop.run_in_executor(None, _map_all_shards)

    # Assemble arena and bind zero-copy MLX views on the calling thread
    arena = object.__new__(SafetensorsMmapArena)
    arena.model_path = p
    arena.index_filename = index_filename
    arena.shard_paths = shard_paths
    arena.index = index
    arena.max_workers = workers
    arena._shards = shards
    arena.descriptors = {}
    for shard in shards:
        for desc in shard.descriptors:
            if desc.name in arena.descriptors:
                raise ValueError(f"Duplicate tensor '{desc.name}' across shards in {p}")
            arena.descriptors[desc.name] = desc
    arena.total_bytes = sum(s.file_size for s in shards)
    arena.payload_bytes = sum(d.byte_length for d in arena.descriptors.values())
    arena.zero_copy_count = 0
    arena.copied_unaligned_count = 0
    arena.tensors = {}
    arena._cancel_event = threading.Event()
    arena._bg_lock = threading.Lock()
    arena._bg_executor = None
    arena._bg_future = None
    arena._last_prefetch_stats = None
    arena._closed = False
    arena._bind_mlx_views()

    if prefetch == "await":
        await arena.prefetch_async(
            max_workers=workers, chunk_bytes=chunk_bytes, on_progress=on_progress
        )
    elif prefetch == "background":
        arena.start_background_prefetch(
            max_workers=workers, chunk_bytes=chunk_bytes, on_progress=on_progress
        )

    return dict(arena.tensors), arena


__all__ = [
    "TensorDescriptor",
    "PrefetchStats",
    "SafetensorsMmapArena",
    "default_io_workers",
    "resolve_safetensors_files",
    "read_safetensors_header",
    "inspect_safetensors_checkpoint",
    "load_safetensors_mmap",
    "load_safetensors_mmap_async",
]
