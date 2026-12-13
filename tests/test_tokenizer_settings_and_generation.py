"""Tests for checkpoint-driven TokenizerSettings, EOG stopping, Jinja chat templates,
streaming detokenization, strict config admission, and live xLSTM-7B CLI termination."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer

from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_block import mLSTMBlock
from xlstm_metal.mlx_jit.blocks.slstm.slstm_block import sLSTMBlock
from xlstm_metal.mlx_jit.generate import xLSTMRunner
from xlstm_metal.mlx_jit.tokenizer import (
    BPEStreamingDetokenizer,
    TokenizerBlock,
    TokenizerConfig,
    TokenizerSettings,
    add_llama_vocabulary_endings,
)
from xlstm_metal.mlx_jit.utils.config_loader import load_config


def _make_bytelevel_tokenizer_file(path: Path, extra_vocab: dict[str, int], special_tokens: list[tuple[int, str]]) -> None:
    """Build a minimal valid ByteLevel BPE tokenizer.json file on disk."""
    # Seed printable ASCII + UTF-8 byte tokens via ByteLevel alphabet
    from xlstm_metal.mlx_jit.tokenizer.block import _gpt2_byte_decoder

    byte_to_char = {v: k for k, v in _gpt2_byte_decoder().items()}
    vocab: dict[str, int] = {}
    # Assign byte-level single-byte tokens starting at ID 20
    for b in range(256):
        vocab[byte_to_char[b]] = 20 + b
    for piece, tid in extra_vocab.items():
        vocab[piece] = tid

    tok = HFTokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    tok_json = json.loads(tok.to_str())
    tok_json["added_tokens"] = [
        {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for tid, content in special_tokens
    ]
    path.write_text(json.dumps(tok_json), encoding="utf-8")


def test_non_xlstm_checkpoint_has_zero_hardcoded_defaults(tmp_path):
    """Non-xLSTM token IDs and multi-EOS lists come purely from checkpoint JSONs (never 50304/0/1)."""
    _make_bytelevel_tokenizer_file(
        tmp_path / "tokenizer.json",
        extra_vocab={},
        special_tokens=[(5, "<bos>"), (6, "<pad>"), (7, "</s>"), (9, "<|eot_id|>"), (11, "<|im_end|>")],
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 300,
                "bos_token_id": 5,
                "pad_token_id": 6,
                "eos_token_id": 7,
                "force_bos_token_insert": False,
            }
        )
    )
    # Instruct generation_config extends base eos_token_id [7] -> [7, 9]
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 5, "pad_token_id": 6, "eos_token_id": [7, 9]})
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<bos>",
                "pad_token": "<pad>",
                "eos_token": "</s>",
                "add_bos_token": True,
                "add_eos_token": False,
            }
        )
    )

    tb = TokenizerBlock(TokenizerConfig(model_path=str(tmp_path)))
    assert tb.bos_token_id == 5
    assert tb.pad_token_id == 6
    assert tb.eos_token_id == 7
    # Includes config/gen_config [7, 9] AND llama.cpp EOG vocabulary marker <|im_end|> (11)
    assert tb.eos_token_ids == frozenset({7, 9, 11})
    assert tb.add_bos_token is True
    assert tb.add_eos_token is False
    assert tb.has_chat_template is False
    # Never leaks xLSTM's hardcoded 50304/0/1
    assert 0 not in tb.eos_token_ids
    assert tb.vocab_size < 300


def test_llama_eog_family_exclusions():
    """Harmony/Solar exclude <|end|>; Gemma 4/PaddleOCR exclude </s>."""
    # Harmony / Solar Open: has <|return|> and <|call|> alongside <|end|>
    harmony_vocab = {"<|return|>": 10, "<|call|>": 11, "<|end|>": 12, "<|endoftext|>": 13}
    eog_h: set[int] = set()
    add_llama_vocabulary_endings(eog_h, harmony_vocab.get)
    assert 10 in eog_h and 11 in eog_h and 13 in eog_h
    assert 12 not in eog_h  # <|end|> excluded

    # Gemma 4 / PaddleOCR: has <|tool_response> alongside </s>
    gemma_vocab = {"<|tool_response>": 20, "</s>": 21, "<end_of_turn>": 22}
    eog_g: set[int] = set()
    add_llama_vocabulary_endings(eog_g, gemma_vocab.get)
    assert 20 in eog_g and 22 in eog_g
    assert 21 not in eog_g  # </s> excluded


def test_conflicting_and_oob_checkpoint_metadata_rejected(tmp_path):
    """Conflicting BOS/EOS or out-of-vocab IDs fail closed at admission."""
    # 1. Out-of-vocab eos_token_id
    d1 = tmp_path / "oob"
    d1.mkdir()
    (d1 / "config.json").write_text(json.dumps({"vocab_size": 100, "eos_token_id": 100}))
    with pytest.raises(ValueError, match="outside model vocab_size"):
        TokenizerSettings.from_model_dir(d1)

    # 2. Disjoint conflicting eos_token_id between config.json and generation_config.json
    d2 = tmp_path / "conflict"
    d2.mkdir()
    (d2 / "config.json").write_text(json.dumps({"vocab_size": 100, "eos_token_id": 2}))
    (d2 / "generation_config.json").write_text(json.dumps({"eos_token_id": 9}))
    with pytest.raises(ValueError, match="Conflicting 'eos_token_id'"):
        TokenizerSettings.from_model_dir(d2)

    # 3. Conflicting bos_token_id between config.json and tokenizer_config.json named marker
    d3 = tmp_path / "bos_conflict"
    d3.mkdir()
    _make_bytelevel_tokenizer_file(d3 / "tokenizer.json", extra_vocab={}, special_tokens=[(5, "<bos>")])
    (d3 / "config.json").write_text(json.dumps({"vocab_size": 300, "bos_token_id": 8}))
    (d3 / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>"}))
    with pytest.raises(ValueError, match="Conflicting bos_token_id"):
        TokenizerSettings.from_model_dir(d3)


def test_jinja_chat_template_and_streaming_utf8_detokenizer(tmp_path):
    """chat_template.jinja renders via sandboxed Jinja2, and BPEStreamingDetokenizer handles split UTF-8."""
    _make_bytelevel_tokenizer_file(
        tmp_path / "tokenizer.json",
        extra_vocab={},
        special_tokens=[(0, "<|im_start|>"), (1, "<|im_end|>")],
    )
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 300, "eos_token_id": 1}))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|im_start|>", "eos_token": "<|im_end|>"})
    )
    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
        encoding="utf-8",
    )

    tb = TokenizerBlock(TokenizerConfig(model_path=str(tmp_path)))
    assert tb.has_chat_template is True
    rendered = tb.apply_chat_template(
        [{"role": "user", "content": "Café 🚀"}],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert rendered == "<|im_start|>user\nCafé 🚀<|im_end|>\n<|im_start|>assistant\n"

    # Streaming detokenization of split multi-byte UTF-8 (leading space + é + 🚀) must emit zero U+FFFD
    sample = " Paris — Café 🚀!"
    ids = tb.encode(sample).tolist()
    detok = tb.make_detokenizer(skip_special_tokens=True)
    assert isinstance(detok, BPEStreamingDetokenizer)
    pieces = []
    for tid in [0] + ids + [1]:  # surround with special tokens that must be skipped
        detok.add_token(tid)
        seg = detok.last_segment
        assert "\ufffd" not in seg
        pieces.append(seg)
    detok.finalize()
    pieces.append(detok.last_segment)
    assert "".join(pieces) == sample
    assert detok.text == tb.decode([0] + ids + [1], skip_special_tokens=True)


def test_strict_config_admission_rejects_missing_architecture_keys(tmp_path):
    """load_config and block from_config reject missing architectural fields instead of fabricating defaults."""
    (tmp_path / "config.json").write_text(json.dumps({"embedding_dim": 256, "vocab_size": 100}))
    with pytest.raises(ValueError, match="Missing required model config fields"):
        load_config(str(tmp_path))

    with pytest.raises(KeyError, match="mLSTMBlock.from_config missing required checkpoint keys"):
        mLSTMBlock.from_config(0, {"embedding_dim": 256, "num_heads": 4, "qk_dim_factor": 0.5, "v_dim_factor": 1.0})

    with pytest.raises(KeyError, match="sLSTMBlock.from_config missing required checkpoint keys"):
        sLSTMBlock.from_config(0, {"embedding_dim": 256})


@pytest.mark.skipif(not Path("xlstm_7b_model/config.json").exists(), reason="xlstm_7b_model checkpoint not present")
def test_xlstm_7b_checkpoint_tokenizer_and_runner_agreement():
    """TokenizerSettings, TokenizerBlock, and xLSTMRunner all resolve identical xLSTM-7B EOG settings."""
    tb = TokenizerBlock(TokenizerConfig(model_path="xlstm_7b_model"))
    runner = xLSTMRunner("xlstm_7b_model", load_weights=False)
    try:
        assert tb.bos_token_id == 0
        assert tb.pad_token_id == 1
        assert tb.eos_token_id == 2
        assert tb.eos_token_ids == frozenset({0, 2})
        assert tb.add_bos_token is True
        assert tb.has_chat_template is False

        assert runner.bos_token_id == tb.bos_token_id
        assert runner.pad_token_id == tb.pad_token_id
        assert runner.eos_token_id == tb.eos_token_id
        assert runner.eos_token_ids == tb.eos_token_ids
        assert runner.default_stop_tokens == [0, 2]
        assert runner.force_bos_token_insert is True
    finally:
        runner.close()


@pytest.mark.skipif(not Path("xlstm_7b_model/config.json").exists(), reason="xlstm_7b_model checkpoint not present")
def test_xlstm_7b_cli_stops_naturally_on_both_eog_ids():
    """Production generate.py CLI stops naturally before max_tokens on real prompts emitting EOG IDs."""
    # 1. Verify --info surfaces full EOG stop set [0, 2]
    info_proc = subprocess.run(
        [sys.executable, "generate.py", "--model", "xlstm_7b_model", "--info"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Stop tokens (EOG): [0, 2]" in info_proc.stdout

    # 2. Live model check: confirm both stop ID 2 ('!') and stop ID 0 ('<|endoftext|>') halt generation early
    runner = xLSTMRunner("xlstm_7b_model", prefetch="background")
    tb = TokenizerBlock(TokenizerConfig(model_path="xlstm_7b_model"))
    try:
        # 1. Prompt that naturally ends with '!' (ID 2) well before 64 tokens
        p_bang = "Congratulations on your graduation"
        ids_bang = list(
            runner.stream_generate(
                tb.encode(p_bang).tolist(), max_tokens=64, temperature=0.0
            )
        )
        assert len(ids_bang) < 64, f"Expected natural stop before 64 tokens, got {len(ids_bang)}"
        assert ids_bang[-1] == 2
        text_bang = tb.decode(ids_bang, skip_special_tokens=True)
        assert text_bang.endswith("!")

        # Streaming detokenizer matches batch decode character-for-character
        detok = tb.make_detokenizer(skip_special_tokens=True)
        for tid in ids_bang:
            detok.add_token(tid)
        detok.finalize()
        assert detok.text == text_bang

        # 2. Prompt that naturally terminates with <|endoftext|> (ID 0) well before 180 tokens
        p_note = "Write a short thank-you note to a friend who helped you move.\n\nDear"
        ids_note = list(
            runner.stream_generate(
                tb.encode(p_note).tolist(), max_tokens=180, temperature=0.0
            )
        )
        assert len(ids_note) < 180, f"Expected natural EOG stop before 180 tokens, got {len(ids_note)}"
        assert ids_note[-1] == 0
        text_note = tb.decode(ids_note, skip_special_tokens=True)
        assert "regards" in text_note.lower() and "[Your Name]" in text_note and "<|endoftext|>" not in text_note

        # 3. Production CLI --stream and batch modes match on the graduation prompt
        cli_batch = subprocess.run(
            [
                sys.executable, "generate.py",
                "--model", "xlstm_7b_model",
                "--prompt", p_bang,
                "--max-tokens", "64",
                "--temperature", "0.0",
            ],
            capture_output=True, text=True, check=True,
        )
        cli_stream = subprocess.run(
            [
                sys.executable, "generate.py",
                "--model", "xlstm_7b_model",
                "--prompt", p_bang,
                "--max-tokens", "64",
                "--temperature", "0.0",
                "--stream",
            ],
            capture_output=True, text=True, check=True,
        )
        expected_line = p_bang + text_bang
        assert expected_line in cli_batch.stdout
        assert expected_line in cli_stream.stdout
    finally:
        runner.close()
