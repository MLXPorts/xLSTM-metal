"""Automated HTTP & SSE tests for the OpenAI-compatible xLSTM-Metal API server."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import mlx.core as mx
import numpy as np
import pytest

from tests.test_safetensors_mmap_loader import _write_tiny_xlstm_checkpoint
from tests.test_tokenizer_settings_and_generation import _make_bytelevel_tokenizer_file
from xlstm_metal.mlx_jit.server import ServerConfig, _format_plain_transcript, xLSTMOpenAIServer


def _build_servable_tiny_checkpoint(root: Path, *, with_chat_template: bool = True) -> None:
    """Create a complete minimal 2-block xLSTM checkpoint with tokenizer.json and optional Jinja template."""
    _write_tiny_xlstm_checkpoint(root, sharded=True)
    # Tiny checkpoint has vocab_size=32? Bump vocab_size to 300 so ByteLevel bytes fit cleanly!
    # Rebuild tiny checkpoint cleanly with vocab=300:
    cfg = json.loads((root / "config.json").read_text())
    vocab, d, nh, qk_dim, ffn = 300, 256, 2, 128, 512
    cfg["vocab_size"] = vocab
    cfg["bos_token_id"] = 0
    cfg["pad_token_id"] = 1
    cfg["eos_token_id"] = 2
    cfg["force_bos_token_insert"] = True
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 0, "pad_token_id": 1, "eos_token_id": 2})
    )
    _make_bytelevel_tokenizer_file(
        root / "tokenizer.json",
        extra_vocab={},
        special_tokens=[(0, "<|endoftext|>"), (1, "<|padding|>"), (2, "<|im_end|>")],
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|endoftext|>", "eos_token": "<|im_end|>", "pad_token": "<|padding|>"})
    )
    if with_chat_template:
        (root / "chat_template.jinja").write_text(
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant: {% endif %}",
            encoding="utf-8",
        )

    # Rewrite embedding & lm_head shards to vocab=300 so tensor shapes match config.json
    from tests.test_safetensors_mmap_loader import _write_safetensors

    rng = np.random.RandomState(7)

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

    # Replace sharded layout cleanly with single model.safetensors
    for old in root.glob("model*"):
        old.unlink()
    _write_safetensors(
        root / "model.safetensors",
        [(k, "F32", tensors[k].shape, tensors[k].tobytes()) for k in sorted(tensors.keys())],
    )


@pytest.mark.parametrize(
    "role_mapping, expected_stops",
    [
        (None, ["\nUser:", "\nAssistant:"]),
        ({"user": "Q", "assistant": "A"}, ["\nQ:", "\nA:"]),
        ({"stop": "###"}, ["###"]),
        ({"stop": ""}, []),
    ],
)
def test_plain_transcript_stops_on_either_turn_label(role_mapping, expected_stops):
    """Template-free checkpoints must stop before starting another turn under either label."""
    _, stops = _format_plain_transcript([{"role": "user", "content": "hi"}], role_mapping=role_mapping)
    assert stops == expected_stops


def test_plain_transcript_normalizes_leading_spaces_across_turns():
    """Plain transcript formatting never snowballs leading spaces across multi-turn history."""
    prompt, _ = _format_plain_transcript(
        [
            {"role": "system", "content": "System rules"},
            {"role": "user", "content": "  Hi there"},
            {"role": "assistant", "content": "   Hello there!"},
            {"role": "user", "content": "Show code"},
            {"role": "assistant", "content": "\n```kotlin\nfun f() = 1\n```"},
            {"role": "user", "content": "Next"},
        ]
    )
    assert prompt == (
        "System rules\n"
        "User: Hi there\n"
        "Assistant: Hello there!\n"
        "User: Show code\n"
        "Assistant:\n```kotlin\nfun f() = 1\n```\n"
        "User: Next\n"
        "Assistant:"
    )

    # Empty assistant history produces "Assistant:" with no trailing space
    prompt_empty, _ = _format_plain_transcript(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "   "}, {"role": "user", "content": "Again"}]
    )
    assert "\nAssistant:\nUser: Again\nAssistant:" in prompt_empty


def _start_test_server(cfg: ServerConfig):
    server = xLSTMOpenAIServer.from_config(cfg)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_openai_server_endpoints_sse_prefix_cache_and_errors(tmp_path):
    """Verify /health, /v1/models, /v1/chat/completions, /v1/completions, SSE, CORS, prefix cache, and 400/404."""
    _build_servable_tiny_checkpoint(tmp_path, with_chat_template=True)
    server, thread = _start_test_server(
        ServerConfig(model_path=str(tmp_path), host="127.0.0.1", port=0, model_id="tiny-xlstm", prefetch="blocking")
    )
    try:
        base = server.base_url
        with httpx.Client(base_url=base, timeout=30.0) as client:
            # 1. GET /health
            r = client.get("/health")
            assert r.status_code == 200
            h = r.json()
            assert h["status"] == "ok" and h["model"] == "tiny-xlstm"
            assert h["has_chat_template"] is True
            assert h["eos_token_ids"] == [0, 2]

            # 2. GET /v1/models + CORS OPTIONS
            r_opt = client.options("/v1/chat/completions")
            assert r_opt.status_code == 204
            assert r_opt.headers["Access-Control-Allow-Origin"] == "*"

            r_mod = client.get("/v1/models")
            assert r_mod.status_code == 200
            mods = r_mod.json()
            assert mods["object"] == "list"
            assert mods["data"][0]["id"] == "tiny-xlstm"

            # 3. Non-streaming POST /v1/chat/completions (turn 1)
            turn1_req = {
                "model": "tiny-xlstm",
                "messages": [{"role": "user", "content": "Hello there"}],
                "max_tokens": 6,
                "temperature": 0.0,
            }
            r1 = client.post("/v1/chat/completions", json=turn1_req)
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["object"] == "chat.completion"
            assert d1["model"] == "tiny-xlstm"
            assert d1["choices"][0]["message"]["role"] == "assistant"
            assert d1["choices"][0]["finish_reason"] in ("length", "stop")
            assert d1["usage"]["prompt_tokens"] > 0
            assert d1["usage"]["completion_tokens"] > 0
            turn1_reply = d1["choices"][0]["message"]["content"]

            # 4. Streaming SSE POST /v1/chat/completions with same prompt must match non-streaming text verbatim
            sse_chunks = []
            saw_done = False
            saw_usage = False
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={**turn1_req, "stream": True, "stream_options": {"include_usage": True}},
            ) as rs:
                assert rs.status_code == 200
                assert "text/event-stream" in rs.headers["content-type"]
                for line in rs.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[len("data: "):]
                    if data == "[DONE]":
                        saw_done = True
                        break
                    evt = json.loads(data)
                    assert evt["object"] == "chat.completion.chunk"
                    if evt.get("usage"):
                        saw_usage = True
                    if evt["choices"]:
                        delta = evt["choices"][0]["delta"]
                        if "content" in delta:
                            sse_chunks.append(delta["content"])
            assert saw_done is True
            assert saw_usage is True
            assert "".join(sse_chunks) == turn1_reply

            # 5. Multi-turn prefix cache hit: turn 2 extends turn 1, must report cached_tokens > 0
            turn2_messages = [
                {"role": "user", "content": "Hello there"},
                {"role": "assistant", "content": turn1_reply},
                {"role": "user", "content": "Follow up"},
            ]
            r2 = client.post(
                "/v1/chat/completions",
                json={"model": "tiny-xlstm", "messages": turn2_messages, "max_tokens": 4, "temperature": 0.0},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

            # Verify cached result is bit-exact against uncached fresh execution!
            server.engine._prefix_cache.clear()
            r2_fresh = client.post(
                "/v1/chat/completions",
                json={"model": "tiny-xlstm", "messages": turn2_messages, "max_tokens": 4, "temperature": 0.0},
            )
            assert r2_fresh.status_code == 200
            assert r2_fresh.json()["choices"][0]["message"]["content"] == d2["choices"][0]["message"]["content"]
            assert r2_fresh.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

            # 6. POST /v1/completions (text completion) + explicit stop string suppression
            rc = client.post(
                "/v1/completions",
                json={"model": "tiny-xlstm", "prompt": "Once upon a time", "max_tokens": 5, "temperature": 0.0},
            )
            assert rc.status_code == 200
            dc = rc.json()
            assert dc["object"] == "text_completion"
            full_comp = dc["choices"][0]["text"]
            assert isinstance(full_comp, str)
            if len(full_comp) >= 2:
                stop_str = full_comp[1:2]
                rc_stop = client.post(
                    "/v1/completions",
                    json={
                        "model": "tiny-xlstm",
                        "prompt": "Once upon a time",
                        "max_tokens": 5,
                        "temperature": 0.0,
                        "stop": [stop_str],
                    },
                )
                assert rc_stop.status_code == 200
                dcs = rc_stop.json()
                assert dcs["choices"][0]["finish_reason"] == "stop"
                assert stop_str not in dcs["choices"][0]["text"]

            # 7. Concurrent HTTP connections must both succeed cleanly via dedicated MLX GPU thread
            from concurrent.futures import ThreadPoolExecutor

            def _hit(i: int) -> int:
                with httpx.Client(base_url=base, timeout=30.0) as c2:
                    resp = c2.post(
                        "/v1/completions",
                        json={"model": "tiny-xlstm", "prompt": f"Concurrent {i}", "max_tokens": 3, "temperature": 0.0},
                    )
                    return resp.status_code

            with ThreadPoolExecutor(max_workers=4) as ex:
                codes = list(ex.map(_hit, range(4)))
            assert codes == [200, 200, 200, 200]

            # 7b. Sampling penalties (repetition / presence / frequency) and server-side max_tokens_cap
            r_base = client.post(
                "/v1/completions",
                json={"model": "tiny-xlstm", "prompt": "Repeat check", "max_tokens": 6, "temperature": 0.0},
            )
            assert r_base.status_code == 200
            r_pen = client.post(
                "/v1/completions",
                json={
                    "model": "tiny-xlstm",
                    "prompt": "Repeat check",
                    "max_tokens": 6,
                    "temperature": 0.0,
                    "repetition_penalty": 5.0,
                    "presence_penalty": 1.0,
                    "frequency_penalty": 0.5,
                },
            )
            assert r_pen.status_code == 200
            assert r_pen.json()["usage"]["completion_tokens"] <= 6

            # Invalid repetition_penalty <= 0 returns 400
            r_bad_pen = client.post(
                "/v1/completions",
                json={"model": "tiny-xlstm", "prompt": "Repeat check", "repetition_penalty": 0.0},
            )
            assert r_bad_pen.status_code == 400

            # 8. Error handling (400 invalid params, 404 unknown route)
            r_bad = client.post("/v1/chat/completions", json={"model": "tiny-xlstm", "messages": []})
            assert r_bad.status_code == 400
            assert "error" in r_bad.json()

            r_404 = client.get("/v1/nonexistent")
            assert r_404.status_code == 404
            assert "error" in r_404.json()
    finally:
        server.close()
        thread.join(timeout=5.0)


def test_server_max_tokens_cap_and_stop_token_override(tmp_path):
    """ServerConfig enforces max_tokens_cap, stop_token_ids override, and extra_stop_strings."""
    _build_servable_tiny_checkpoint(tmp_path)
    server, thread = _start_test_server(
        ServerConfig(
            model_path=str(tmp_path),
            host="127.0.0.1",
            port=0,
            max_tokens_cap=3,
            stop_token_ids=(0,),
            extra_stop_strings=("STOP_NOW",),
        )
    )
    try:
        assert server.engine.stop_token_ids == frozenset({0})
        with httpx.Client(base_url=server.base_url, timeout=30.0) as client:
            r = client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-xlstm",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_completion_tokens": 128000,
                    "temperature": 0.0,
                },
            )
            assert r.status_code == 200
            assert r.json()["usage"]["completion_tokens"] <= 3
    finally:
        server.close()
        thread.join(timeout=5.0)


def test_serve_cli_help():
    """serve.py --help exits cleanly."""
    proc = subprocess.run([sys.executable, "serve.py", "--help"], capture_output=True, text=True, check=True)
    assert "--model" in proc.stdout
    assert "--port" in proc.stdout
    assert "--chat-template" in proc.stdout
    assert "--max-tokens-cap" in proc.stdout
    assert "--stop-token-ids" in proc.stdout
    assert "--repetition-penalty" in proc.stdout


@pytest.mark.skipif(not Path("xlstm_7b_model/config.json").exists(), reason="xlstm_7b_model checkpoint not present")
def test_openai_server_live_xlstm_7b_completions_and_chat_sse():
    """Live xlstm_7b_model serves /v1/completions (natural EOG stop) and streaming /v1/chat/completions."""
    server, thread = _start_test_server(
        ServerConfig(model_path="xlstm_7b_model", host="127.0.0.1", port=0, prefetch="background")
    )
    try:
        with httpx.Client(base_url=server.base_url, timeout=60.0) as client:
            # 1. /v1/completions stops naturally on '!' (ID 2)
            r = client.post(
                "/v1/completions",
                json={
                    "model": "xlstm_7b_model",
                    "prompt": "Congratulations on your graduation",
                    "max_tokens": 32,
                    "temperature": 0.0,
                },
            )
            assert r.status_code == 200
            data = r.json()
            assert data["choices"][0]["text"] == " from high school!"
            assert data["choices"][0]["finish_reason"] == "stop"
            assert data["usage"]["completion_tokens"] == 4

            # 2. Streaming /v1/chat/completions with multimodal content array + stop string
            pieces = []
            finish = None
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "xlstm_7b_model",
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "What is the capital of France?"}],
                        }
                    ],
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "stream": True,
                },
            ) as rs:
                assert rs.status_code == 200
                for line in rs.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[len("data: "):]
                    if raw == "[DONE]":
                        break
                    evt = json.loads(raw)
                    if evt["choices"]:
                        ch = evt["choices"][0]
                        if "content" in ch["delta"]:
                            pieces.append(ch["delta"]["content"])
                        if ch["finish_reason"] is not None:
                            finish = ch["finish_reason"]
            reply = "".join(pieces)
            assert "Paris" in reply
            assert not reply.startswith(" "), f"Plain-transcript chat reply should not have leading space: {reply!r}"
            assert finish in ("stop", "length")

            # 3. Multi-turn plain-transcript chat preserves prefix cache and does not snowball leading spaces
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "xlstm_7b_model",
                    "messages": [
                        {"role": "user", "content": "What is the capital of France?"},
                        {"role": "assistant", "content": reply},
                        {"role": "user", "content": "And what is the capital of Japan?"},
                    ],
                    "max_tokens": 24,
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            reply2 = d2["choices"][0]["message"]["content"]
            assert "Tokyo" in reply2
            assert not reply2.startswith(" "), f"Turn 2 reply snowballed leading space: {reply2!r}"
            assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    finally:
        server.close()
        thread.join(timeout=5.0)
