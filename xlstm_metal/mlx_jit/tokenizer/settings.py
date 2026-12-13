#!/usr/bin/env python
"""Checkpoint-driven tokenizer, special-token, EOG, and chat-template admission.

Reads all checkpoint metadata directly from the model directory's JSON/Jinja
files without hardcoding model-specific token IDs or prompt strings:

- ``config.json``
- ``generation_config.json`` (optional)
- ``tokenizer_config.json`` (optional)
- ``special_tokens_map.json`` (optional)
- ``tokenizer.json`` (optional when only numeric config exists)
- ``chat_template.jinja`` (optional)

Vocabulary end-of-generation (EOG) marker spellings and family exclusions are
adapted from ``llama_vocab::impl::load`` in ``ggml-org/llama.cpp``
(``src/llama-vocab.cpp``, commit ``23b8cc49911d502d8e9710e98ad5dee5b637cf79``,
Copyright (c) 2023-2026 The ggml authors, MIT License).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

# Standard EOG vocabulary spellings adapted from ggml-org/llama.cpp (MIT License).
LLAMA_EOG_MARKERS: Tuple[str, ...] = (
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
)


def _read_optional_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _extract_token_string(value: Any, key: str) -> Optional[str]:
    """Extract a HuggingFace special-token string from either a string or AddedToken dict."""
    if value is None:
        return None
    if isinstance(value, str):
        if not value:
            raise ValueError(f"Empty token string for '{key}'")
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if not isinstance(content, str) or not content:
            raise ValueError(f"Invalid AddedToken object for '{key}': {value!r}")
        return content
    raise ValueError(f"Unsupported token value for '{key}': {value!r}")


def _extract_id_set(value: Any, key: str, vocab_size: Optional[int]) -> Set[int]:
    """Parse a scalar int or list of ints into a validated token-ID set."""
    if value is None:
        return set()
    raw_items: Sequence[Any] = value if isinstance(value, list) else [value]
    if not raw_items:
        raise ValueError(f"Empty token ID list for '{key}'")
    ids: Set[int] = set()
    for item in raw_items:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"Invalid token ID {item!r} for '{key}'")
        if vocab_size is not None and item >= vocab_size:
            raise ValueError(
                f"Token ID {item} for '{key}' is outside model vocab_size {vocab_size}"
            )
        ids.add(item)
    return ids


def add_llama_vocabulary_endings(
    eog_ids: Set[int],
    lookup: Callable[[str], Optional[int]],
) -> None:
    """Add all matching llama.cpp EOG markers to ``eog_ids`` with family exclusions.

    Deterministic regardless of vocabulary iteration order because every known
    marker spelling is collected into the set.
    """
    for marker in LLAMA_EOG_MARKERS:
        tid = lookup(marker)
        if tid is not None:
            eog_ids.add(tid)

    # Harmony and Solar Open use <|end|> as an intra-response delimiter.
    if (lookup("<|return|>") is not None or lookup("<|flush|>") is not None) and (
        lookup("<|call|>") is not None or lookup("<|calls|>") is not None
    ):
        end_id = lookup("<|end|>")
        if end_id is not None:
            eog_ids.discard(end_id)

    # Gemma 4 and PaddleOCR distinguish </s> from tool responses.
    if lookup("<|tool_response>") is not None:
        eos_id = lookup("</s>")
        if eos_id is not None:
            eog_ids.discard(eos_id)


@dataclass(frozen=True)
class TokenizerSettings:
    """Validated, immutable special-token, EOG, and chat-template configuration."""

    vocab_size: int
    tokenizer_vocab_size: Optional[int]
    bos_token_id: Optional[int]
    eos_token_id: Optional[int]
    pad_token_id: Optional[int]
    eos_token_ids: FrozenSet[int]
    special_token_ids: FrozenSet[int]
    bos_token: Optional[str]
    eos_token: Optional[str]
    pad_token: Optional[str]
    add_bos_token: bool
    add_eos_token: bool
    chat_template: Optional[str]
    decoder_spec: Optional[Dict[str, Any]]

    def is_stop_token(self, token_id: int) -> bool:
        return int(token_id) in self.eos_token_ids

    @property
    def sorted_stop_tokens(self) -> List[int]:
        return sorted(self.eos_token_ids)

    @property
    def has_chat_template(self) -> bool:
        return bool(self.chat_template)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        model_config: Optional[Dict[str, Any]] = None,
        require_eog: bool = False,
    ) -> "TokenizerSettings":
        """Parse and cross-validate all tokenizer/generation metadata from ``model_dir``."""
        root = Path(model_dir)
        cfg = model_config if model_config is not None else _read_optional_json(root / "config.json")
        gen_cfg = _read_optional_json(root / "generation_config.json")
        tok_cfg = _read_optional_json(root / "tokenizer_config.json")
        special_map = _read_optional_json(root / "special_tokens_map.json")
        tok_json = _read_optional_json(root / "tokenizer.json")

        # Build piece -> id lookup table from tokenizer.json (model.vocab + added_tokens)
        vocab_table: Dict[str, int] = {}
        special_ids: Set[int] = set()
        decoder_spec = tok_json.get("decoder") if isinstance(tok_json.get("decoder"), dict) else None

        model_section = tok_json.get("model")
        if isinstance(model_section, dict) and isinstance(model_section.get("vocab"), dict):
            raw_vocab = model_section["vocab"]
            for piece, tid in raw_vocab.items():
                if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                    vocab_table[piece] = tid

        added_tokens = tok_json.get("added_tokens")
        if added_tokens is not None:
            if not isinstance(added_tokens, list):
                raise ValueError("tokenizer.json 'added_tokens' must be a list")
            for entry in added_tokens:
                if not isinstance(entry, dict):
                    raise ValueError(f"Invalid added_tokens entry: {entry!r}")
                content = entry.get("content")
                tid = entry.get("id")
                if not isinstance(content, str) or isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                    raise ValueError(f"Invalid added_tokens entry: {entry!r}")
                if content in vocab_table and vocab_table[content] != tid:
                    raise ValueError(
                        f"Conflicting IDs for token '{content}' in tokenizer.json: "
                        f"{vocab_table[content]} vs {tid}"
                    )
                vocab_table[content] = tid
                if entry.get("special", False):
                    special_ids.add(tid)

        # Also validate added_tokens_decoder consistency when present in tokenizer_config.json
        decoder_map = tok_cfg.get("added_tokens_decoder")
        if decoder_map is not None:
            if not isinstance(decoder_map, dict):
                raise ValueError("tokenizer_config.json 'added_tokens_decoder' must be an object")
            for raw_id, entry in decoder_map.items():
                if not isinstance(entry, dict) or not isinstance(entry.get("content"), str):
                    raise ValueError(f"Invalid added_tokens_decoder entry '{raw_id}': {entry!r}")
                tid = int(raw_id)
                piece = entry["content"]
                if piece in vocab_table and vocab_table[piece] != tid:
                    raise ValueError(
                        f"Inconsistent added_tokens_decoder for '{piece}': "
                        f"tokenizer.json has {vocab_table[piece]}, decoder has {tid}"
                    )
                if not vocab_table:
                    # Allow metadata-only checkpoints that ship tokenizer_config.json without tokenizer.json
                    vocab_table[piece] = tid
                if entry.get("special", False):
                    special_ids.add(tid)

        tokenizer_vocab_size: Optional[int] = (max(vocab_table.values()) + 1) if vocab_table else None
        raw_cfg_vocab = cfg.get("vocab_size")
        if raw_cfg_vocab is not None:
            if isinstance(raw_cfg_vocab, bool) or not isinstance(raw_cfg_vocab, int) or raw_cfg_vocab <= 0:
                raise ValueError(f"Invalid vocab_size in config.json: {raw_cfg_vocab!r}")
            vocab_size = raw_cfg_vocab
        elif tokenizer_vocab_size is not None:
            vocab_size = tokenizer_vocab_size
        else:
            raise ValueError(f"Cannot determine vocab_size from {root}: missing config.json and tokenizer.json")

        def _checked_id(tid: int, key: str) -> int:
            if tid < 0 or tid >= vocab_size:
                raise ValueError(f"Token ID {tid} for '{key}' outside model vocab_size {vocab_size}")
            return tid

        def _lookup(piece: str) -> Optional[int]:
            tid = vocab_table.get(piece)
            if tid is None:
                return None
            return _checked_id(tid, piece)

        def _bind_unique(current: Optional[int], new_id: Optional[int], name: str) -> Optional[int]:
            if new_id is None:
                return current
            if current is not None and current != new_id:
                raise ValueError(f"Conflicting {name}: {current} vs {new_id}")
            return new_id

        def _resolve_named(key: str) -> Tuple[Optional[str], Optional[int]]:
            chosen: Optional[str] = None
            for doc_name, doc in (("tokenizer_config.json", tok_cfg), ("special_tokens_map.json", special_map)):
                if key not in doc or doc[key] is None:
                    continue
                piece = _extract_token_string(doc[key], f"{doc_name}:{key}")
                if chosen is not None and piece != chosen:
                    raise ValueError(f"Conflicting '{key}' strings: {chosen!r} vs {piece!r}")
                chosen = piece
            if chosen is None:
                return None, None
            if not vocab_table:
                return chosen, None
            tid = _lookup(chosen)
            if tid is None:
                raise ValueError(f"Named tokenizer marker '{key}' = {chosen!r} not found in vocabulary")
            return chosen, tid

        bos_token, bos_id = _resolve_named("bos_token")
        pad_token, pad_id = _resolve_named("pad_token")
        eos_token, eos_named_id = _resolve_named("eos_token")

        for doc_name, doc in (
            ("config.json", cfg),
            ("generation_config.json", gen_cfg),
            ("tokenizer_config.json", tok_cfg),
        ):
            if doc.get("bos_token_id") is not None:
                ids = _extract_id_set(doc["bos_token_id"], f"{doc_name}:bos_token_id", vocab_size)
                if len(ids) != 1:
                    raise ValueError(f"Expected single bos_token_id in {doc_name}, got {sorted(ids)}")
                bos_id = _bind_unique(bos_id, next(iter(ids)), "bos_token_id")
            if doc.get("pad_token_id") is not None:
                ids = _extract_id_set(doc["pad_token_id"], f"{doc_name}:pad_token_id", vocab_size)
                if len(ids) != 1:
                    raise ValueError(f"Expected single pad_token_id in {doc_name}, got {sorted(ids)}")
                pad_id = _bind_unique(pad_id, next(iter(ids)), "pad_token_id")

        # Resolve all EOG IDs: explicit numeric keys (scalar or list), named markers, and llama.cpp spellings.
        eog_ids: Set[int] = set()
        primary_eos_id: Optional[int] = None
        for key in ("eos_token_id", "eot_token_id", "eom_token_id"):
            per_key_ids: Optional[Set[int]] = None
            for doc_name, doc in (
                ("config.json", cfg),
                ("generation_config.json", gen_cfg),
                ("tokenizer_config.json", tok_cfg),
            ):
                if doc.get(key) is None:
                    continue
                next_ids = _extract_id_set(doc[key], f"{doc_name}:{key}", vocab_size)
                if per_key_ids is not None and per_key_ids != next_ids:
                    # Instruct checkpoints (e.g. Llama 3 / GLM) legitimately extend
                    # config.json's base eos_token_id with additional stop IDs in
                    # generation_config.json; reject disjoint/contradictory declarations.
                    if doc_name == "generation_config.json" and per_key_ids.issubset(next_ids):
                        per_key_ids = next_ids
                    else:
                        raise ValueError(
                            f"Conflicting '{key}' across checkpoint files: {sorted(per_key_ids)} vs {sorted(next_ids)}"
                        )
                else:
                    per_key_ids = next_ids
            if per_key_ids:
                if key == "eos_token_id" and primary_eos_id is None:
                    # Preserve canonical single EOS ID from config/generation_config when declared
                    raw_primary = gen_cfg.get("eos_token_id", cfg.get("eos_token_id"))
                    if isinstance(raw_primary, list):
                        primary_eos_id = int(raw_primary[0])
                    elif isinstance(raw_primary, int):
                        primary_eos_id = int(raw_primary)
                    else:
                        primary_eos_id = min(per_key_ids)
                eog_ids.update(per_key_ids)

        if eos_named_id is not None:
            eog_ids.add(eos_named_id)
            if primary_eos_id is None:
                primary_eos_id = eos_named_id

        for marker_key in ("eot_token", "eom_token"):
            _, tid = _resolve_named(marker_key)
            if tid is not None:
                eog_ids.add(tid)

        if vocab_table:
            add_llama_vocabulary_endings(eog_ids, _lookup)

        if require_eog and not eog_ids:
            raise ValueError(f"No end-of-generation stop tokens found in {root}")

        add_bos = bool(cfg.get("force_bos_token_insert", False) or tok_cfg.get("add_bos_token", False))
        add_eos = bool(tok_cfg.get("add_eos_token", False))

        # Chat template: prefer standalone chat_template.jinja over tokenizer_config.json
        chat_template: Optional[str] = None
        chat_jinja_path = root / "chat_template.jinja"
        if chat_jinja_path.exists():
            chat_template = chat_jinja_path.read_text(encoding="utf-8")
        elif isinstance(tok_cfg.get("chat_template"), str) and tok_cfg["chat_template"]:
            chat_template = tok_cfg["chat_template"]

        return cls(
            vocab_size=vocab_size,
            tokenizer_vocab_size=tokenizer_vocab_size,
            bos_token_id=bos_id,
            eos_token_id=primary_eos_id,
            pad_token_id=pad_id,
            eos_token_ids=frozenset(eog_ids),
            special_token_ids=frozenset(special_ids),
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            add_bos_token=add_bos,
            add_eos_token=add_eos,
            chat_template=chat_template,
            decoder_spec=decoder_spec,
        )


__all__ = [
    "LLAMA_EOG_MARKERS",
    "TokenizerSettings",
    "add_llama_vocabulary_endings",
]
