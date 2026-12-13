#!/usr/bin/env python
"""
Tokenizer Block for MAD System

Wraps HuggingFace ``tokenizers`` with checkpoint-driven metadata admission
(:class:`TokenizerSettings`), Jinja2 chat-template rendering, and linear-time
streaming detokenization (adapted from ``mlx_lm.tokenizer_utils``, Copyright
Apple Inc., MIT License).
"""

from __future__ import annotations

import abc
import datetime
import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Union

try:
    from tokenizers import Tokenizer as _HFTokenizer
except ImportError:
    _HFTokenizer = None

import mlx.core as mx

from .settings import TokenizerSettings


@functools.lru_cache(maxsize=1)
def _gpt2_byte_decoder() -> Dict[str, int]:
    """OpenAI GPT-2 / ByteLevel BPE unicode-to-byte inverse table."""
    char_to_bytes: Dict[str, int] = {}
    limits = [
        0,
        ord("!"),
        ord("~") + 1,
        ord("¡"),
        ord("¬") + 1,
        ord("®"),
        ord("ÿ") + 1,
    ]
    n = 0
    for i, (start, stop) in enumerate(zip(limits, limits[1:])):
        if i % 2 == 0:
            for b in range(start, stop):
                char_to_bytes[chr(2**8 + n)] = b
                n += 1
        else:
            for b in range(start, stop):
                char_to_bytes[chr(b)] = b
    return char_to_bytes


class StreamingDetokenizer(abc.ABC):
    """Stateful streaming detokenizer matching ``mlx_lm.tokenizer_utils`` semantics."""

    text: str
    tokens: List[int]
    offset: int

    @abc.abstractmethod
    def reset(self) -> None:
        """Reset streaming buffers."""

    @abc.abstractmethod
    def add_token(self, token: int) -> None:
        """Append one generated token ID."""

    @abc.abstractmethod
    def finalize(self) -> None:
        """Flush any buffered bytes at end of generation."""

    @property
    def last_segment(self) -> str:
        """Return newly completed UTF-8 text since the previous read."""
        text = self.text
        segment = text[self.offset :]
        self.offset = len(text)
        return segment


class NaiveStreamingDetokenizer(StreamingDetokenizer):
    """Universal streaming detokenizer backed directly by ``tokenizers.Tokenizer``."""

    def __init__(self, tokenizer: Any, *, skip_special_tokens: bool = True) -> None:
        self._tokenizer = tokenizer
        self._skip_special = skip_special_tokens
        self.reset()

    def reset(self) -> None:
        self.offset = 0
        self.tokens = []
        self._text = ""
        self._current_tokens: List[int] = []
        self._current_text = ""

    def add_token(self, token: int) -> None:
        tid = int(token)
        self.tokens.append(tid)
        self._current_tokens.append(tid)

    def finalize(self) -> None:
        if self._current_tokens:
            self._text += self._tokenizer.decode(
                self._current_tokens, skip_special_tokens=self._skip_special
            )
            self._current_tokens.clear()
            self._current_text = ""

    @property
    def text(self) -> str:
        if self._current_tokens:
            decoded = self._tokenizer.decode(
                self._current_tokens, skip_special_tokens=self._skip_special
            )
            if decoded.endswith("\ufffd"):
                decoded = decoded.rstrip("\ufffd")
            self._current_text = decoded
            if self._current_text and self._current_text[-1] == "\n":
                self._text += self._current_text
                self._current_tokens.clear()
                self._current_text = ""
        return self._text + self._current_text


class BPEStreamingDetokenizer(StreamingDetokenizer):
    """Linear-time streaming detokenizer for ByteLevel BPE tokenizers (e.g., GPT-NeoX / xLSTM)."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        special_token_ids: FrozenSet[int] = frozenset(),
        skip_special_tokens: bool = True,
    ) -> None:
        vocab = tokenizer.get_vocab()
        max_id = max(vocab.values(), default=-1)
        table_len = max(tokenizer.get_vocab_size(), max_id + 1)
        self.tokenmap: List[str] = [""] * table_len
        for piece, tid in vocab.items():
            if 0 <= tid < table_len:
                self.tokenmap[tid] = piece
        self._special_ids = special_token_ids if skip_special_tokens else frozenset()
        self._byte_decoder = _gpt2_byte_decoder()
        self.reset()

    def reset(self) -> None:
        self.offset = 0
        self._unflushed = ""
        self.text = ""
        self.tokens = []

    def _decode_bytes(self, seq: str) -> str:
        bd = self._byte_decoder
        barr = bytearray()
        for ch in seq:
            b = bd.get(ch)
            if b is not None:
                barr.append(b)
            else:
                barr.extend(ch.encode("utf-8"))
        return barr.decode("utf-8", "replace")

    def add_token(self, token: int) -> None:
        tid = int(token)
        self.tokens.append(tid)
        if tid in self._special_ids:
            return
        if 0 <= tid < len(self.tokenmap):
            self._unflushed += self.tokenmap[tid]
        decoded = self._decode_bytes(self._unflushed)
        if not decoded.endswith("\ufffd"):
            self.text += decoded
            self._unflushed = ""

    def finalize(self) -> None:
        if self._unflushed:
            self.text += self._decode_bytes(self._unflushed)
            self._unflushed = ""


class SPMStreamingDetokenizer(StreamingDetokenizer):
    """Linear-time streaming detokenizer for SentencePiece tokenizers."""

    _sep = "\u2581".encode("utf-8")

    def __init__(
        self,
        tokenizer: Any,
        *,
        trim_space: bool = True,
        special_token_ids: FrozenSet[int] = frozenset(),
        skip_special_tokens: bool = True,
    ) -> None:
        self.trim_space = trim_space
        self._special_ids = special_token_ids if skip_special_tokens else frozenset()
        vocab = tokenizer.get_vocab()
        max_id = max(vocab.values(), default=-1)
        table_len = max(tokenizer.get_vocab_size(), max_id + 1)
        self.tokenmap: List[bytes] = [b""] * table_len
        for tok, tid in vocab.items():
            if 0 <= tid < table_len:
                if tok.startswith("<0x") and tok.endswith(">") and len(tok) == 6:
                    self.tokenmap[tid] = bytes([int(tok[3:5], 16)])
                else:
                    self.tokenmap[tid] = tok.encode("utf-8")
        self.reset()

    def reset(self) -> None:
        self.offset = 0
        self._unflushed = b""
        self.text = ""
        self.tokens = []

    def _try_flush(self, force: bool = False) -> None:
        decoded = self._unflushed.replace(self._sep, b" ").decode("utf-8", "replace")
        if not force and decoded.endswith("\ufffd"):
            return
        if not self.text and self.trim_space and decoded.startswith(" "):
            decoded = decoded[1:]
        self.text += decoded
        self._unflushed = b""

    def add_token(self, token: int) -> None:
        tid = int(token)
        self.tokens.append(tid)
        if tid in self._special_ids:
            return
        if 0 <= tid < len(self.tokenmap):
            self._unflushed += self.tokenmap[tid]
        self._try_flush(force=False)

    def finalize(self) -> None:
        if self._unflushed:
            self._try_flush(force=True)


def _select_detokenizer(
    tokenizer: Any,
    settings: TokenizerSettings,
    *,
    skip_special_tokens: bool = True,
) -> StreamingDetokenizer:
    """Select the fastest matching streaming detokenizer from ``tokenizer.json`` decoder metadata."""
    decoder = settings.decoder_spec
    if isinstance(decoder, dict):
        dtype = decoder.get("type")
        if dtype == "ByteLevel":
            return BPEStreamingDetokenizer(
                tokenizer,
                special_token_ids=settings.special_token_ids,
                skip_special_tokens=skip_special_tokens,
            )
        if dtype == "Sequence" and isinstance(decoder.get("decoders"), list):
            decoders = decoder["decoders"]
            has_spm_replace = any(
                isinstance(d, dict) and d.get("type") == "Replace" and d.get("content") == " "
                for d in decoders
            )
            has_byte_fallback = any(
                isinstance(d, dict) and d.get("type") == "ByteFallback" for d in decoders
            )
            if has_spm_replace and has_byte_fallback:
                has_strip = any(
                    isinstance(d, dict) and d.get("type") == "Strip" and d.get("start") == 1
                    for d in decoders
                )
                return SPMStreamingDetokenizer(
                    tokenizer,
                    trim_space=has_strip,
                    special_token_ids=settings.special_token_ids,
                    skip_special_tokens=skip_special_tokens,
                )
    return NaiveStreamingDetokenizer(tokenizer, skip_special_tokens=skip_special_tokens)


def _render_chat_template(
    template_source: str,
    messages: Sequence[Dict[str, Any]],
    *,
    settings: TokenizerSettings,
    add_generation_prompt: bool = True,
    **extra_kwargs: Any,
) -> str:
    """Render a checkpoint Jinja2 chat template in a sandboxed environment."""
    try:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as exc:
        raise ImportError(
            "Rendering a checkpoint chat_template requires 'jinja2'. Install it via pip install jinja2."
        ) from exc

    def _raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    def _strftime_now(fmt: str) -> str:
        return datetime.datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now

    template = env.from_string(template_source)
    context: Dict[str, Any] = {
        "messages": list(messages),
        "add_generation_prompt": add_generation_prompt,
        "bos_token": settings.bos_token or "",
        "eos_token": settings.eos_token or "",
        "pad_token": settings.pad_token or "",
    }
    context.update(extra_kwargs)
    return template.render(**context)


@dataclass
class TokenizerConfig:
    """Configuration for :class:`TokenizerBlock`.

    All special token IDs and vocabulary dimensions are resolved from the
    checkpoint's JSON files via :class:`TokenizerSettings`; optional fields
    below exist strictly as explicit caller overrides.
    """

    model_path: str
    vocab_size: Optional[int] = None
    eos_token_id: Optional[int] = None
    bos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None


class TokenizerBlock:
    """Tokenizer block backed by HuggingFace ``tokenizers`` + checkpoint admission settings."""

    def __init__(self, config: TokenizerConfig):
        self.config = config
        self._tokenizer = None
        self._settings: Optional[TokenizerSettings] = None
        self._load_tokenizer()

    def _load_tokenizer(self) -> None:
        """Lazy initialization hook."""
        pass

    def _ensure_tokenizer(self) -> None:
        if self._tokenizer is not None:
            return
        if _HFTokenizer is None:
            raise ImportError(
                "The 'tokenizers' package is required. Install it via pip install tokenizers."
            )

        model_dir = Path(self.config.model_path)
        tokenizer_path = model_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")

        self._tokenizer = _HFTokenizer.from_file(str(tokenizer_path))
        self._settings = TokenizerSettings.from_model_dir(model_dir)

    @property
    def settings(self) -> TokenizerSettings:
        """Return validated checkpoint :class:`TokenizerSettings`."""
        self._ensure_tokenizer()
        assert self._settings is not None
        return self._settings

    def encode(self, text: Union[str, List[str]]) -> mx.array:
        """Encode text (or batch of strings) to MLX token ID array."""
        self._ensure_tokenizer()
        if isinstance(text, str):
            encoding = self._tokenizer.encode(text, add_special_tokens=False)
            return mx.array(encoding.ids, dtype=mx.int32)
        encodings = self._tokenizer.encode_batch(text, add_special_tokens=False)
        return mx.array([enc.ids for enc in encodings], dtype=mx.int32)

    def decode(
        self,
        ids: Union[mx.array, List[int], List[List[int]]],
        *,
        skip_special_tokens: bool = True,
    ) -> Union[str, List[str]]:
        """Decode token IDs to text."""
        self._ensure_tokenizer()
        if isinstance(ids, mx.array):
            ids = ids.tolist()
        if not ids:
            return ""
        if isinstance(ids[0], list):
            return [
                self._tokenizer.decode(seq, skip_special_tokens=skip_special_tokens)
                for seq in ids
            ]
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def make_detokenizer(self, *, skip_special_tokens: bool = True) -> StreamingDetokenizer:
        """Create a fresh stateful streaming detokenizer for incremental output."""
        self._ensure_tokenizer()
        assert self._settings is not None
        return _select_detokenizer(
            self._tokenizer, self._settings, skip_special_tokens=skip_special_tokens
        )

    @property
    def has_chat_template(self) -> bool:
        return self.settings.has_chat_template

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        **template_kwargs: Any,
    ) -> Union[str, List[int]]:
        """Render the checkpoint's Jinja chat template (no hardcoded prompt wrapping)."""
        s = self.settings
        if not s.chat_template:
            raise ValueError(
                f"Checkpoint at '{self.config.model_path}' defines no chat_template in "
                "chat_template.jinja or tokenizer_config.json."
            )
        rendered = _render_chat_template(
            s.chat_template,
            messages,
            settings=s,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )
        if tokenize:
            return list(self._tokenizer.encode(rendered, add_special_tokens=False).ids)
        return rendered

    @property
    def vocab_size(self) -> int:
        if self.config.vocab_size is not None:
            return self.config.vocab_size
        s = self.settings
        return s.tokenizer_vocab_size or s.vocab_size

    @property
    def eos_token_id(self) -> Optional[int]:
        if self.config.eos_token_id is not None:
            return self.config.eos_token_id
        return self.settings.eos_token_id

    @property
    def eos_token_ids(self) -> FrozenSet[int]:
        ids = set(self.settings.eos_token_ids)
        if self.config.eos_token_id is not None:
            ids.add(self.config.eos_token_id)
        return frozenset(ids)

    @property
    def bos_token_id(self) -> Optional[int]:
        if self.config.bos_token_id is not None:
            return self.config.bos_token_id
        return self.settings.bos_token_id

    @property
    def pad_token_id(self) -> Optional[int]:
        if self.config.pad_token_id is not None:
            return self.config.pad_token_id
        return self.settings.pad_token_id

    @property
    def add_bos_token(self) -> bool:
        return self.settings.add_bos_token

    @property
    def add_eos_token(self) -> bool:
        return self.settings.add_eos_token


__all__ = [
    "BPEStreamingDetokenizer",
    "NaiveStreamingDetokenizer",
    "SPMStreamingDetokenizer",
    "StreamingDetokenizer",
    "TokenizerBlock",
    "TokenizerConfig",
    "TokenizerSettings",
]
