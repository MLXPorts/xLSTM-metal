#!/usr/bin/env python
"""OpenAI-compatible HTTP & SSE API server for xLSTM-Metal.

Zero external web-framework dependencies (uses Python stdlib ``http.server``
with ``ThreadingHTTPServer``, matching ``mlx_lm.server`` conventions):

Endpoints
---------
- ``GET  /health``
- ``GET  /v1/models`` (and ``/models``)
- ``POST /v1/chat/completions`` (and ``/chat/completions``)
- ``POST /v1/completions`` (and ``/completions``)
- ``OPTIONS *`` (CORS preflight)

Features
--------
- Full JSON and Server-Sent Events (``"stream": true``) responses compatible
  with OpenAI SDKs, Open WebUI, Continue, and standard chat clients.
- Constant-memory recurrent ``(C, n, m)`` prefix-state caching across multi-turn
  conversations (prefills only newly appended turn tokens and reports
  ``usage.prompt_tokens_details.cached_tokens``).
- Checkpoint-driven EOG stop tokens (via :class:`TokenizerSettings`),
  sandboxed Jinja2 chat templates (checkpoint ``chat_template.jinja`` /
  ``tokenizer_config.json`` or explicit ``--chat-template``), suffix-buffered
  stop-string matching, and linear-time streaming UTF-8 detokenization.
- Immediate generation cancellation on SSE client disconnect.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import mlx.core as mx

from xlstm_metal.mlx_jit.generate import xLSTMRunner
from xlstm_metal.mlx_jit.tokenizer import TokenizerBlock, TokenizerConfig

logger = logging.getLogger("xlstm_metal.server")


def _extract_message_text(content: Any) -> str:
    """Normalize OpenAI message content (string or content-part array) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    raise ValueError(f"Unsupported message content type: {type(content).__name__}")


def _normalize_messages(raw_messages: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("'messages' must be a non-empty list of message objects")
    normalized: List[Dict[str, Any]] = []
    for msg in raw_messages:
        if not isinstance(msg, dict) or "role" not in msg:
            raise ValueError(f"Each message must be an object with 'role': {msg!r}")
        entry = dict(msg)
        entry["role"] = str(msg["role"])
        entry["content"] = _extract_message_text(msg.get("content"))
        normalized.append(entry)
    return normalized


def _format_plain_transcript(
    messages: Sequence[Dict[str, Any]],
    role_mapping: Optional[Dict[str, str]] = None,
) -> Tuple[str, List[str]]:
    """Format messages for base checkpoints that define no chat_template.

    Mirrors ``mlx_lm.server.convert_chat`` so standard OpenAI chat clients can
    still talk to base completion checkpoints without injecting hidden
    model-specific control tokens. Returns ``(prompt_text, implicit_stop_strings)``.
    """
    rm = role_mapping or {}
    system_prefix = rm.get("system_prompt", "")
    user_label = rm.get("user", "User")
    assistant_label = rm.get("assistant", "Assistant")
    # Base checkpoints continue the transcript pattern with further turns under
    # either label, so both end the reply. An explicit "stop" replaces both.
    if "stop" in rm:
        stops = [rm["stop"]] if rm["stop"] else []
    else:
        stops = [f"\n{user_label}:", f"\n{assistant_label}:"]

    lines: List[str] = []
    if system_prefix:
        lines.append(system_prefix)
    for m in messages:
        role = m["role"]
        content = m.get("content", "")
        if role == "system":
            if content:
                lines.append(content)
        else:
            if role == "user":
                label = user_label
            elif role == "assistant":
                label = assistant_label
            else:
                label = role.capitalize()
            # Strip leading ASCII spaces so historical assistant turns never
            # double up the single delimiter space after "Label:" and snowball
            # across turns (preserving leading newlines/tabs).
            body = content.lstrip(" ")
            if not body or body.startswith("\n"):
                lines.append(f"{label}:{body}")
            else:
                lines.append(f"{label}: {body}")

    if not messages or messages[-1]["role"] != "assistant":
        lines.append(f"{assistant_label}:")

    prompt = "\n".join(lines)
    return prompt, stops


def _clone_state(state: Optional[List[Any]]) -> Optional[List[Any]]:
    """Shallow-copy the per-layer state container (MLX arrays are immutable)."""
    if state is None:
        return None
    return [tuple(s) if isinstance(s, (tuple, list)) else s for s in state]


class RecurrentPrefixCache:
    """Constant-memory LRU cache of recurrent ``(C, n, m)`` states keyed by exact token prefix.

    Because xLSTM compresses arbitrary context length into a fixed-size per-layer
    ``(C, n, m)`` state, caching the end state of each turn lets follow-up chat
    turns reuse the exact prefix state and prefill only the newly appended tokens.
    """

    def __init__(self, max_entries: int = 2) -> None:
        self.max_entries = max(0, int(max_entries))
        self._entries: "OrderedDict[Tuple[int, ...], List[Any]]" = OrderedDict()

    def lookup(self, token_ids: Sequence[int]) -> Tuple[int, Optional[List[Any]]]:
        """Find the longest strict prefix in cache (leaving >=1 token to score next logit).

        Returns ``(matched_prefix_len, state)``.
        """
        if self.max_entries <= 0 or len(token_ids) <= 1:
            return 0, None
        best_key: Optional[Tuple[int, ...]] = None
        best_len = 0
        seq_tuple = tuple(token_ids)
        for key in self._entries:
            klen = len(key)
            # Strictly shorter than token_ids so at least 1 token runs forward to emit logits
            if best_len < klen < len(seq_tuple) and seq_tuple[:klen] == key:
                best_len = klen
                best_key = key
        if best_key is None:
            return 0, None
        self._entries.move_to_end(best_key)
        return best_len, _clone_state(self._entries[best_key])

    def store(self, token_ids: Sequence[int], state: Optional[List[Any]]) -> None:
        if self.max_entries <= 0 or state is None or not token_ids:
            return
        key = tuple(int(t) for t in token_ids)
        self._entries[key] = _clone_state(state)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()


@dataclass
class GenerationChunk:
    """One incremental token/text step emitted by :class:`xLSTMAPIEngine`."""

    text: str
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class ServerConfig:
    """Configuration for :class:`xLSTMOpenAIServer`."""

    model_path: str
    host: str = "127.0.0.1"
    port: int = 8080
    model_id: Optional[str] = None
    chat_template_path: Optional[str] = None
    prefetch: str = "background"
    max_workers: Optional[int] = None
    default_max_tokens: int = 512
    max_tokens_cap: Optional[int] = None
    default_repetition_penalty: float = 1.0
    extra_stop_strings: List[str] = field(default_factory=list)
    stop_token_ids: Optional[List[int]] = None
    cache_sessions: int = 2
    cors_origin: str = "*"


class xLSTMAPIEngine:
    """Thread-safe inference engine with a dedicated MLX GPU worker thread.

    MLX binds GPU streams per thread; routing all model execution onto one
    dedicated worker thread (initialized with ``mx.new_stream``) eliminates
    cross-thread ``Stream(gpu, 0)`` errors across concurrent HTTP connections
    while keeping HTTP/SSE I/O completely decoupled.
    """

    def __init__(
        self,
        runner: xLSTMRunner,
        tokenizer: TokenizerBlock,
        *,
        model_id: Optional[str] = None,
        chat_template_override: Optional[str] = None,
        default_max_tokens: int = 512,
        max_tokens_cap: Optional[int] = None,
        default_repetition_penalty: float = 1.0,
        extra_stop_strings: Optional[Sequence[str]] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        cache_sessions: int = 2,
    ) -> None:
        self.runner = runner
        self.tokenizer = tokenizer
        self.model_id = model_id or Path(runner.model_path).name
        self.default_max_tokens = int(default_max_tokens)
        self.max_tokens_cap = int(max_tokens_cap) if max_tokens_cap is not None else None
        self.default_repetition_penalty = float(default_repetition_penalty)
        self.extra_stop_strings = [s for s in (extra_stop_strings or []) if s]
        self.stop_token_ids = (
            frozenset(int(t) for t in stop_token_ids)
            if stop_token_ids is not None
            else runner.eos_token_ids
        )
        self.created = int(time.time())
        self._chat_template_override = chat_template_override
        self._prefix_cache = RecurrentPrefixCache(max_entries=cache_sessions)
        self._job_queue: "queue.Queue[Optional[Tuple[Dict[str, Any], queue.Queue, threading.Event]]]" = queue.Queue()
        self._closed = False
        # Materialize any lazy module-init parameters on the constructing thread
        # before the dedicated GPU worker thread uses them (no-op for mmap views).
        mx.eval(self.runner.model.parameters())

        self._worker = threading.Thread(
            target=self._gpu_worker_loop, name="xlstm-gpu", daemon=True
        )
        self._worker.start()

        # Eagerly initialize tokenizer metadata once at server boot
        _ = self.tokenizer.settings

        if not self.has_chat_template:
            logger.info(
                "Checkpoint '%s' defines no chat_template; /v1/chat/completions will use "
                "neutral transcript formatting unless --chat-template is provided.",
                self.model_id,
            )

    def _gpu_worker_loop(self) -> None:
        """Dedicated MLX worker thread owning its own GPU stream."""
        mx.set_default_stream(mx.new_stream(mx.default_device()))
        while True:
            item = self._job_queue.get()
            if item is None:
                return
            params, out_q, cancel_ev = item
            try:
                for chunk in self._run_generation_locked(cancel_ev=cancel_ev, **params):
                    out_q.put(chunk)
                    if cancel_ev.is_set():
                        break
            except Exception as exc:
                out_q.put(exc)
            finally:
                out_q.put(None)

    @property
    def has_chat_template(self) -> bool:
        return bool(self._chat_template_override) or self.tokenizer.has_chat_template

    def render_chat_prompt(
        self,
        messages: List[Dict[str, Any]],
        *,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        role_mapping: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[int], List[str]]:
        """Encode OpenAI chat messages into token IDs plus any implicit stop strings."""
        if self._chat_template_override is not None:
            from xlstm_metal.mlx_jit.tokenizer.block import _render_chat_template

            rendered = _render_chat_template(
                self._chat_template_override,
                messages,
                settings=self.tokenizer.settings,
                add_generation_prompt=True,
                **(chat_template_kwargs or {}),
            )
            return self.tokenizer.encode(rendered).tolist(), []

        if self.tokenizer.has_chat_template:
            ids = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                **(chat_template_kwargs or {}),
            )
            return [int(t) for t in ids], []

        prompt_text, implicit_stops = _format_plain_transcript(messages, role_mapping=role_mapping)
        return self.tokenizer.encode(prompt_text).tolist(), implicit_stops

    def generate_stream(
        self,
        prompt_token_ids: Sequence[int],
        *,
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stop_strings: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        strip_leading_space: bool = False,
    ) -> Iterator[GenerationChunk]:
        """Enqueue generation on the dedicated MLX worker thread and stream chunks back."""
        if self._closed:
            raise RuntimeError("xLSTMAPIEngine is closed")
        limit = self.default_max_tokens if max_tokens is None else int(max_tokens)
        if limit < 0:
            raise ValueError(f"max_tokens must be >= 0, got {limit}")
        if self.max_tokens_cap is not None and limit > self.max_tokens_cap:
            limit = self.max_tokens_cap

        rp = self.default_repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        if rp <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {rp}")

        merged_stops = list(stop_strings or [])
        for s in self.extra_stop_strings:
            if s not in merged_stops:
                merged_stops.append(s)

        out_q: "queue.Queue[Any]" = queue.Queue()
        cancel_ev = threading.Event()
        params = {
            "prompt_token_ids": list(prompt_token_ids),
            "limit": limit,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "stop_strings": merged_stops,
            "seed": seed,
            "repetition_penalty": rp,
            "presence_penalty": float(presence_penalty),
            "frequency_penalty": float(frequency_penalty),
            "strip_leading_space": bool(strip_leading_space),
        }
        self._job_queue.put((params, out_q, cancel_ev))
        try:
            while True:
                item = out_q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancel_ev.set()

    def _run_generation_locked(
        self,
        *,
        prompt_token_ids: Sequence[int],
        limit: int,
        temperature: float,
        top_p: Optional[float],
        top_k: Optional[int],
        stop_strings: Sequence[str],
        seed: Optional[int],
        repetition_penalty: float,
        presence_penalty: float,
        frequency_penalty: float,
        strip_leading_space: bool,
        cancel_ev: threading.Event,
    ) -> Iterator[GenerationChunk]:
        """Execute generation on the dedicated MLX GPU thread with prefix-state caching."""
        stops = [s for s in stop_strings if isinstance(s, str) and s]
        max_stop_len = max((len(s) for s in stops), default=0)

        if seed is not None:
            mx.random.seed(int(seed))

        prepared = self.runner._prepare_prompt(prompt_token_ids)
        prompt_len = len(prepared)

        if limit == 0:
            yield GenerationChunk(
                text="",
                finish_reason="length",
                prompt_tokens=prompt_len,
                completion_tokens=0,
                cached_tokens=0,
            )
            return

        matched_len, cached_state = self._prefix_cache.lookup(prepared)
        self.runner.state = cached_state
        suffix = prepared[matched_len:]
        current_ids = mx.array(suffix, dtype=mx.int32).reshape(1, -1)

        stop_id_set = set(self.stop_token_ids)
        detok = self.tokenizer.make_detokenizer(skip_special_tokens=True)
        track_counts = (
            repetition_penalty != 1.0 or presence_penalty != 0.0 or frequency_penalty != 0.0
        )
        token_counts: Dict[int, int] = {}

        generated_ids: List[int] = []
        pending = ""
        leading_space_pending = bool(strip_leading_space)
        finish_reason: Optional[str] = None
        prompt_end_state: Optional[List[Any]] = None

        for step_idx in range(limit):
            if cancel_ev.is_set():
                return
            next_tok = self.runner.generate_next_token(
                current_ids,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                token_counts=token_counts if track_counts else None,
            )
            if step_idx == 0:
                prompt_end_state = _clone_state(self.runner.state)
            tid = int(next_tok.item())
            if track_counts:
                token_counts[tid] = token_counts.get(tid, 0) + 1
            generated_ids.append(tid)
            detok.add_token(tid)
            seg = detok.last_segment
            if seg:
                if leading_space_pending:
                    leading_space_pending = False
                    if seg.startswith(" "):
                        seg = seg[1:]
                if seg:
                    pending += seg

            matched_stop_idx = -1
            for s in stops:
                idx = pending.find(s)
                if idx != -1 and (matched_stop_idx == -1 or idx < matched_stop_idx):
                    matched_stop_idx = idx

            if matched_stop_idx != -1:
                emit = pending[:matched_stop_idx]
                pending = ""
                finish_reason = "stop"
                if emit:
                    yield GenerationChunk(
                        text=emit,
                        finish_reason=None,
                        prompt_tokens=prompt_len,
                        completion_tokens=len(generated_ids),
                        cached_tokens=matched_len,
                    )
                break

            if tid in stop_id_set:
                detok.finalize()
                tail = detok.last_segment
                if tail:
                    if leading_space_pending:
                        leading_space_pending = False
                        if tail.startswith(" "):
                            tail = tail[1:]
                    if tail:
                        pending += tail
                matched_stop_idx = -1
                for s in stops:
                    idx = pending.find(s)
                    if idx != -1 and (matched_stop_idx == -1 or idx < matched_stop_idx):
                        matched_stop_idx = idx
                emit = pending[:matched_stop_idx] if matched_stop_idx != -1 else pending
                pending = ""
                finish_reason = "stop"
                if emit:
                    yield GenerationChunk(
                        text=emit,
                        finish_reason=None,
                        prompt_tokens=prompt_len,
                        completion_tokens=len(generated_ids),
                        cached_tokens=matched_len,
                    )
                break

            if max_stop_len > 1:
                safe_len = len(pending) - (max_stop_len - 1)
                if safe_len > 0:
                    emit = pending[:safe_len]
                    pending = pending[safe_len:]
                    yield GenerationChunk(
                        text=emit,
                        finish_reason=None,
                        prompt_tokens=prompt_len,
                        completion_tokens=len(generated_ids),
                        cached_tokens=matched_len,
                    )
            elif pending:
                emit = pending
                pending = ""
                yield GenerationChunk(
                    text=emit,
                    finish_reason=None,
                    prompt_tokens=prompt_len,
                    completion_tokens=len(generated_ids),
                    cached_tokens=matched_len,
                )

            current_ids = mx.reshape(next_tok, (1, 1))

        if finish_reason is None:
            detok.finalize()
            tail = detok.last_segment
            if tail:
                if leading_space_pending:
                    leading_space_pending = False
                    if tail.startswith(" "):
                        tail = tail[1:]
                if tail:
                    pending += tail
            matched_stop_idx = -1
            for s in stops:
                idx = pending.find(s)
                if idx != -1 and (matched_stop_idx == -1 or idx < matched_stop_idx):
                    matched_stop_idx = idx
            if matched_stop_idx != -1:
                emit = pending[:matched_stop_idx]
                finish_reason = "stop"
            else:
                emit = pending
                finish_reason = "length"
            pending = ""
            if emit:
                yield GenerationChunk(
                    text=emit,
                    finish_reason=None,
                    prompt_tokens=prompt_len,
                    completion_tokens=len(generated_ids),
                    cached_tokens=matched_len,
                )

        if generated_ids:
            if prompt_end_state is not None and len(generated_ids) > 1 and self._prefix_cache.max_entries >= 2:
                self._prefix_cache.store(prepared, prompt_end_state)
            evaluated_prefix = prepared + generated_ids[:-1]
            self._prefix_cache.store(evaluated_prefix, self.runner.state)

        yield GenerationChunk(
            text="",
            finish_reason=finish_reason,
            prompt_tokens=prompt_len,
            completion_tokens=len(generated_ids),
            cached_tokens=matched_len,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._job_queue.put(None)
        self._worker.join(timeout=5.0)
        self._prefix_cache.clear()
        self.runner.close()


def _parse_stop_param(raw_stop: Any) -> List[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list) and all(isinstance(s, str) for s in raw_stop):
        return [s for s in raw_stop if s]
    raise ValueError("'stop' must be a string or list of strings")


def _make_handler_class(engine: xLSTMAPIEngine, cors_origin: str):
    """Build a request handler bound to ``engine``."""

    class OpenAIRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), format % args)

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(
                status,
                {"error": {"message": message, "type": err_type, "code": status}},
            )

        def _read_json_body(self) -> Dict[str, Any]:
            length_hdr = self.headers.get("Content-Length")
            if length_hdr is None:
                raise ValueError("Missing Content-Length header")
            length = int(length_hdr)
            if length <= 0:
                raise ValueError("Request body must not be empty")
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON request body must be an object")
            return body

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": engine.model_id,
                        "ready": True,
                        "has_chat_template": engine.has_chat_template,
                        "eos_token_ids": sorted(engine.stop_token_ids),
                    },
                )
                return
            if path in ("/v1/models", "/models"):
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "created": engine.created,
                                "owned_by": "xlstm-metal",
                            }
                        ],
                    },
                )
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found_error")

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/")
            if path in ("/v1/chat/completions", "/chat/completions"):
                self._handle_completion(is_chat=True)
            elif path in ("/v1/completions", "/completions"):
                self._handle_completion(is_chat=False)
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found_error")

        def _handle_completion(self, *, is_chat: bool) -> None:
            try:
                body = self._read_json_body()
                requested_model = str(body.get("model") or engine.model_id)
                stream = bool(body.get("stream", False))
                stream_options = body.get("stream_options") or {}
                include_usage = bool(
                    isinstance(stream_options, dict) and stream_options.get("include_usage", False)
                )

                raw_max = body.get("max_completion_tokens", body.get("max_tokens"))
                max_tokens = int(raw_max) if raw_max is not None else engine.default_max_tokens
                if max_tokens < 0:
                    raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
                temperature = float(body.get("temperature", 0.7))
                if temperature < 0.0:
                    raise ValueError(f"temperature must be >= 0, got {temperature}")
                top_p = float(body["top_p"]) if body.get("top_p") is not None else None
                top_k = int(body["top_k"]) if body.get("top_k") is not None else None
                seed = int(body["seed"]) if body.get("seed") is not None else None
                repetition_penalty = (
                    float(body["repetition_penalty"])
                    if body.get("repetition_penalty") is not None
                    else None
                )
                if repetition_penalty is not None and repetition_penalty <= 0.0:
                    raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")
                presence_penalty = float(body.get("presence_penalty", 0.0))
                frequency_penalty = float(body.get("frequency_penalty", 0.0))
                stop_strings = _parse_stop_param(body.get("stop"))

                strip_leading_space = False
                if is_chat:
                    messages = _normalize_messages(body.get("messages"))
                    chat_kwargs = body.get("chat_template_kwargs")
                    if chat_kwargs is not None and not isinstance(chat_kwargs, dict):
                        raise ValueError("'chat_template_kwargs' must be an object")
                    role_mapping = body.get("role_mapping")
                    if role_mapping is not None and not isinstance(role_mapping, dict):
                        raise ValueError("'role_mapping' must be an object")
                    prompt_ids, implicit_stops = engine.render_chat_prompt(
                        messages,
                        chat_template_kwargs=chat_kwargs,
                        role_mapping=role_mapping,
                    )
                    strip_leading_space = (not engine.has_chat_template) and (
                        not messages or messages[-1]["role"] != "assistant"
                    )
                    for s in implicit_stops:
                        if s not in stop_strings:
                            stop_strings.append(s)
                else:
                    prompt = body.get("prompt")
                    if not isinstance(prompt, str):
                        raise ValueError("'prompt' must be a string")
                    prompt_ids = engine.tokenizer.encode(prompt).tolist()
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            req_id = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
            created = int(time.time())

            gen = engine.generate_stream(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
                seed=seed,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                strip_leading_space=strip_leading_space,
            )

            if not stream:
                parts: List[str] = []
                last_chunk: Optional[GenerationChunk] = None
                try:
                    for ch in gen:
                        if ch.text:
                            parts.append(ch.text)
                        last_chunk = ch
                except Exception as exc:
                    logger.exception("Generation error")
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                    return

                assert last_chunk is not None
                full_text = "".join(parts)
                usage = {
                    "prompt_tokens": last_chunk.prompt_tokens,
                    "completion_tokens": last_chunk.completion_tokens,
                    "total_tokens": last_chunk.prompt_tokens + last_chunk.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": last_chunk.cached_tokens},
                }
                if is_chat:
                    payload = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": requested_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": full_text},
                                "finish_reason": last_chunk.finish_reason,
                            }
                        ],
                        "usage": usage,
                    }
                else:
                    payload = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": requested_model,
                        "choices": [
                            {
                                "index": 0,
                                "text": full_text,
                                "finish_reason": last_chunk.finish_reason,
                            }
                        ],
                        "usage": usage,
                    }
                self._send_json(HTTPStatus.OK, payload)
                return

            # Streaming SSE response
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()

            def _write_sse(data_obj: Any) -> None:
                line = f"data: {json.dumps(data_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            try:
                if is_chat:
                    # Initial role delta per OpenAI chat SSE convention
                    _write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": requested_model,
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                            ],
                        }
                    )

                final_chunk: Optional[GenerationChunk] = None
                for ch in gen:
                    final_chunk = ch
                    if ch.text or ch.finish_reason is not None:
                        if is_chat:
                            delta: Dict[str, Any] = {"content": ch.text} if ch.text else {}
                            _write_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": requested_model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": delta,
                                            "finish_reason": ch.finish_reason,
                                        }
                                    ],
                                }
                            )
                        else:
                            _write_sse(
                                {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": requested_model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "text": ch.text,
                                            "finish_reason": ch.finish_reason,
                                        }
                                    ],
                                }
                            )

                if include_usage and final_chunk is not None:
                    _write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk" if is_chat else "text_completion",
                            "created": created,
                            "model": requested_model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": final_chunk.prompt_tokens,
                                "completion_tokens": final_chunk.completion_tokens,
                                "total_tokens": final_chunk.prompt_tokens + final_chunk.completion_tokens,
                                "prompt_tokens_details": {"cached_tokens": final_chunk.cached_tokens},
                            },
                        }
                    )

                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                logger.info("SSE client disconnected; stopping generation for %s", req_id)
            finally:
                gen.close()

    return OpenAIRequestHandler


class xLSTMOpenAIServer:
    """Lifecycle wrapper around ``ThreadingHTTPServer`` + :class:`xLSTMAPIEngine`."""

    def __init__(self, engine: xLSTMAPIEngine, host: str = "127.0.0.1", port: int = 8080, cors_origin: str = "*") -> None:
        self.engine = engine
        handler_cls = _make_handler_class(engine, cors_origin=cors_origin)
        self._httpd = ThreadingHTTPServer((host, int(port)), handler_cls)
        self.host, self.port = self._httpd.server_address[:2]
        self._serving = False

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_forever(self) -> None:
        self._serving = True
        try:
            self._httpd.serve_forever()
        finally:
            self._serving = False

    def shutdown(self) -> None:
        if self._serving:
            self._httpd.shutdown()
        self._httpd.server_close()

    def close(self) -> None:
        self.shutdown()
        self.engine.close()

    @classmethod
    def from_config(cls, config: ServerConfig) -> "xLSTMOpenAIServer":
        chat_tpl: Optional[str] = None
        if config.chat_template_path:
            chat_tpl = Path(config.chat_template_path).read_text(encoding="utf-8")

        runner = xLSTMRunner(
            config.model_path,
            prefetch=config.prefetch,
            max_workers=config.max_workers,
        )
        tokenizer = TokenizerBlock(TokenizerConfig(model_path=config.model_path))
        engine = xLSTMAPIEngine(
            runner,
            tokenizer,
            model_id=config.model_id,
            chat_template_override=chat_tpl,
            default_max_tokens=config.default_max_tokens,
            max_tokens_cap=config.max_tokens_cap,
            default_repetition_penalty=config.default_repetition_penalty,
            extra_stop_strings=config.extra_stop_strings,
            stop_token_ids=config.stop_token_ids,
            cache_sessions=config.cache_sessions,
        )
        return cls(engine, host=config.host, port=config.port, cors_origin=config.cors_origin)


__all__ = [
    "GenerationChunk",
    "RecurrentPrefixCache",
    "ServerConfig",
    "xLSTMAPIEngine",
    "xLSTMOpenAIServer",
]
