#!/usr/bin/env python
"""
Generic xLSTM Inference Runner (Config-Driven)

Provides text generation interface for any xLSTM model size by loading
configuration from the model directory or HuggingFace Hub.
"""

# Use importlib to set the correct path for imports
import asyncio
import sys
from pathlib import Path
from typing import Callable, FrozenSet, Iterator, Optional, List

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from xlstm_metal.mlx_jit.utils import load_config, resolve_dtype
from xlstm_metal.mlx_jit.models.wired_xlstm import WiredxLSTM
from xlstm_metal.mlx_jit.wiring.auto_wiring import create_auto_wiring
from xlstm_metal.mlx_jit.blocks.soft_cap import soft_cap
from xlstm_metal.mlx_jit.tokenizer.settings import TokenizerSettings


class xLSTMRunner:
    """
    Generic inference runner for xLSTM models (config-driven).

    Automatically loads model configuration from config.json and creates
    the appropriate model architecture. Works with any xLSTM model size.

    Example:
        >>> # From local directory
        >>> runner = xLSTMRunner("xlstm_7b_model")

        >>> # From HuggingFace Hub
        >>> runner = xLSTMRunner.from_pretrained("NX-AI/xLSTM-7b")

        >>> # Generate text
        >>> output = runner.generate("Hello, world!", max_tokens=50)
        >>> print(output)

    Comparison to PyTorch:
        PyTorch: model = AutoModelForCausalLM.from_pretrained("NX-AI/xLSTM-7b")
        MLX:     runner = xLSTMRunner.from_pretrained("NX-AI/xLSTM-7b")
    """

    def __init__(
            self,
            model_path: str,
            show_wiring: bool = False,
            wiring_style: str = "unicode",
            *,
            load_weights: bool = True,
            use_mmap: bool = True,
            prefetch: str = "background",
            max_workers: Optional[int] = None,
    ):
        """
        Initialize xLSTM runner from model directory.

        Args:
            model_path: Path to model directory containing config.json and weights
            load_weights: Set False for fast metadata-only inspection (e.g. ``--info``)
            use_mmap: Zero-copy ``mmap`` + ``mx.from_dlpack`` weight binding (default True)
            prefetch: ``'background'``, ``'blocking'``, or ``'none'`` for cold-page warming
            max_workers: Thread count for divide-and-conquer shard/chunk ingestion
        """
        self.model_path = Path(model_path)

        # Load configuration from model directory
        print(f"Loading configuration from {self.model_path / 'config.json'}...")
        self.config = load_config(str(self.model_path))
        # Use torch_dtype for model weights (float32), not autocast_kernel_dtype (bfloat16)
        # autocast_kernel_dtype is for specific kernel operations only
        self.compute_dtype = resolve_dtype(self.config.get('torch_dtype', 'float32'))
        self.state_dtype = resolve_dtype(self.config.get('inference_state_dtype'))
        self.norm_reduce_force_float32 = self.config.get('norm_reduction_force_float32', True)

        # Extract key parameters for easy access
        self.embedding_dim = self.config['embedding_dim']
        self.num_heads = self.config['num_heads']
        self.num_blocks = self.config['num_blocks']
        self.vocab_size = self.config['vocab_size']
        self.output_logit_soft_cap = self.config['output_logit_soft_cap']

        # Resolve special tokens, EOG stop set, and chat-template metadata from checkpoint files
        self.tokenizer_settings = TokenizerSettings.from_model_dir(
            self.model_path, model_config=self.config
        )
        self.pad_token_id = self.tokenizer_settings.pad_token_id
        self.bos_token_id = self.tokenizer_settings.bos_token_id
        self.eos_token_id = self.tokenizer_settings.eos_token_id
        self.eos_token_ids: FrozenSet[int] = self.tokenizer_settings.eos_token_ids
        self.force_bos_token_insert = self.tokenizer_settings.add_bos_token
        self.add_eos_token = self.tokenizer_settings.add_eos_token
        self.default_stop_tokens = self.tokenizer_settings.sorted_stop_tokens or None

        # Build NCPS wiring/model
        print(f"Creating NCPS auto-wiring ({self.num_blocks} blocks, {self.embedding_dim}d)...")
        self.wiring = create_auto_wiring(str(self.model_path), self.config)
        if show_wiring:
            self.wiring.print_diagram(include_sensory=False, style=wiring_style)

        print("Creating WiredxLSTM model...")
        self.model = WiredxLSTM(
            wiring=self.wiring,
            load_weights=load_weights,
            model_dir=self.model_path,
            compute_dtype=self.compute_dtype,
            state_dtype=self.state_dtype,
            norm_reduce_force_float32=self.norm_reduce_force_float32,
            use_mmap=use_mmap,
            prefetch=prefetch,
            max_workers=max_workers,
        )
        self.model.eval()

        print(f"✓ xLSTM NCPS model created with {self.num_blocks} blocks, {self.embedding_dim}d")

        # State for stateful generation
        self.state = None

    @classmethod
    async def create_async(
            cls,
            model_path: str,
            show_wiring: bool = False,
            wiring_style: str = "unicode",
            *,
            load_weights: bool = True,
            prefetch: str = "await",
            max_workers: Optional[int] = None,
            on_progress: Optional[Callable[[int, int, int, int], None]] = None,
    ) -> "xLSTMRunner":
        """Non-blocking ``asyncio`` factory for :class:`xLSTMRunner`.

        Runs config/wiring discovery off the event loop and binds zero-copy
        mmap weights with parallel divide-and-conquer chunk prefetching.
        """
        loop = asyncio.get_running_loop()
        path = Path(model_path)
        config = await loop.run_in_executor(None, lambda: load_config(str(path)))
        tok_settings, wiring = await asyncio.gather(
            loop.run_in_executor(
                None, lambda: TokenizerSettings.from_model_dir(path, model_config=config)
            ),
            loop.run_in_executor(None, lambda: create_auto_wiring(str(path), config)),
        )
        if show_wiring:
            wiring.print_diagram(include_sensory=False, style=wiring_style)

        runner = object.__new__(cls)
        runner.model_path = path
        runner.config = config
        runner.compute_dtype = resolve_dtype(config.get('torch_dtype', 'float32'))
        runner.state_dtype = resolve_dtype(config.get('inference_state_dtype'))
        runner.norm_reduce_force_float32 = config.get('norm_reduction_force_float32', True)
        runner.embedding_dim = config['embedding_dim']
        runner.num_heads = config['num_heads']
        runner.num_blocks = config['num_blocks']
        runner.vocab_size = config['vocab_size']
        runner.output_logit_soft_cap = config['output_logit_soft_cap']
        runner.tokenizer_settings = tok_settings
        runner.pad_token_id = tok_settings.pad_token_id
        runner.bos_token_id = tok_settings.bos_token_id
        runner.eos_token_id = tok_settings.eos_token_id
        runner.eos_token_ids = tok_settings.eos_token_ids
        runner.force_bos_token_insert = tok_settings.add_bos_token
        runner.add_eos_token = tok_settings.add_eos_token
        runner.default_stop_tokens = tok_settings.sorted_stop_tokens or None
        runner.wiring = wiring
        runner.model = WiredxLSTM(
            wiring=wiring,
            load_weights=False,
            model_dir=path,
            compute_dtype=runner.compute_dtype,
            state_dtype=runner.state_dtype,
            norm_reduce_force_float32=runner.norm_reduce_force_float32,
        )
        if load_weights:
            await runner.model.load_pretrained_weights_async(
                prefetch=prefetch,
                max_workers=max_workers,
                on_progress=on_progress,
            )
        runner.model.eval()
        runner.state = None
        return runner

    def wait_for_weights(self, timeout: Optional[float] = None):
        """Wait for any in-flight background weight prefetching to complete."""
        return self.model.wait_for_weights(timeout=timeout)

    def close(self) -> None:
        """Release any backing mmap arena and stop background prefetch threads."""
        self.model.close()

    @classmethod
    def from_pretrained(
            cls,
            model_id: str,
            cache_dir: Optional[str] = None,
            force_download: bool = False,
            show_wiring: bool = False,
            wiring_style: str = "unicode",
            *,
            load_weights: bool = True,
            use_mmap: bool = True,
            prefetch: str = "background",
            max_workers: Optional[int] = None,
    ):
        """
        Load xLSTM model from HuggingFace Hub or local directory.

        This method matches the PyTorch transformers API and automatically
        downloads the model if needed.

        Args:
            model_id: HuggingFace model ID (e.g., "NX-AI/xLSTM-7b") or local path
            cache_dir: Directory to cache downloaded models (default: ~/.cache/huggingface)
            force_download: Force re-download even if cached

        Returns:
            xLSTMRunner instance with loaded model

        Example:
            >>> # Download from HuggingFace Hub
            >>> runner = xLSTMRunner.from_pretrained("NX-AI/xLSTM-7b")

            >>> # Use local directory
            >>> runner = xLSTMRunner.from_pretrained("./local_model")

            >>> # Custom cache directory
            >>> runner = xLSTMRunner.from_pretrained(
            ...     "NX-AI/xLSTM-7b",
            ...     cache_dir="./my_cache"
            ... )
        """
        model_path = Path(model_id)

        # Check if it's a local path
        if model_path.exists():
            print(f"Loading from local directory: {model_id}")
            return cls(
                model_id,
                show_wiring=show_wiring,
                wiring_style=wiring_style,
                load_weights=load_weights,
                use_mmap=use_mmap,
                prefetch=prefetch,
                max_workers=max_workers,
            )

        # Try to download from HuggingFace Hub
        try:
            from huggingface_hub import snapshot_download

            print(f"Downloading model from HuggingFace Hub: {model_id}")
            downloaded_path = snapshot_download(
                repo_id=model_id,
                cache_dir=cache_dir,
                force_download=force_download,
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"]
            )
            print(f"✓ Model downloaded to: {downloaded_path}")
            return cls(
                downloaded_path,
                show_wiring=show_wiring,
                wiring_style=wiring_style,
                load_weights=load_weights,
                use_mmap=use_mmap,
                prefetch=prefetch,
                max_workers=max_workers,
            )

        except ImportError:
            raise ImportError(
                "huggingface_hub is required to download models from HuggingFace. "
                "Install it with: pip install huggingface_hub"
            )
        except Exception as e:
            raise ValueError(
                f"Could not load model '{model_id}'. "
                f"It's not a local directory and failed to download from HuggingFace Hub. "
                f"Error: {e}"
            )

    def reset_state(self):
        """Reset the internal state for stateful generation."""
        self.state = None

    def forward(
            self,
            input_ids: mx.array,
            state: Optional[dict] = None,
            last_only: bool = False,
    ) -> tuple[mx.array, dict]:
        """
        Forward pass through the model.

        Args:
            input_ids: Input token IDs [B, S]
            state: Optional state dict for stateful generation
            last_only: If True, only run out_norm, lm_head, and soft_cap on the
                final sequence position, returning logits of shape [B, 1, V].

        Returns:
            logits: Output logits [B, S, vocab_size] (or [B, 1, vocab_size] if last_only)
            new_state: Updated state dict
        """
        logits, new_state = self.model(
            input_ids,
            state,
            return_last_states=True,
            last_only=last_only,
        )

        # Apply output soft-cap
        logits_capped = soft_cap(logits, self.output_logit_soft_cap)

        return logits_capped, new_state

    def generate_next_token(
            self,
            input_ids: mx.array,
            temperature: float | mx.array = 1.0,
            top_k: Optional[int | mx.array] = None,
            top_p: Optional[float | mx.array] = None,
            *,
            repetition_penalty: float = 1.0,
            presence_penalty: float = 0.0,
            frequency_penalty: float = 0.0,
            token_counts: Optional[dict[int, int]] = None,
    ) -> mx.array:
        """
        Generate next token given input token IDs.

        Args:
            input_ids: Input token IDs [1, S]
            temperature: Sampling temperature (0.0 for greedy argmax)
            top_k: Top-k sampling (None for no filtering)
            top_p: Nucleus sampling threshold (None or >= 1.0 for no filtering)
            repetition_penalty: Multiplicative penalty for seen tokens (1.0 disables)
            presence_penalty: OpenAI additive penalty for any seen token (0.0 disables)
            frequency_penalty: OpenAI count-scaled penalty for seen tokens (0.0 disables)
            token_counts: Mapping ``{token_id: occurrences}`` for penalty application

        Returns:
            Next token ID as an MLX scalar array
        """
        # Forward pass (only project final position for next-token sampling)
        logits, self.state = self.forward(input_ids, self.state, last_only=True)

        # Get logits for last token
        next_token_logits = logits[0, -1, :]  # [vocab_size]

        # Apply optional repetition / presence / frequency penalties before temperature/sampling
        rp = float(repetition_penalty)
        pp = float(presence_penalty)
        fp = float(frequency_penalty)
        if rp <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {rp}")
        if token_counts and (rp != 1.0 or pp != 0.0 or fp != 0.0):
            vocab_len = next_token_logits.shape[-1]
            seen_ids = [tid for tid, cnt in token_counts.items() if cnt > 0 and 0 <= tid < vocab_len]
            if seen_ids:
                idx_arr = mx.array(seen_ids, dtype=mx.int32)
                orig_selected = mx.take(next_token_logits, idx_arr)
                selected = orig_selected
                if rp != 1.0:
                    rp_arr = mx.array(rp, dtype=selected.dtype)
                    selected = mx.where(selected > 0, selected / rp_arr, selected * rp_arr)
                if pp != 0.0:
                    selected = selected - mx.array(pp, dtype=selected.dtype)
                if fp != 0.0:
                    cnt_arr = mx.array([token_counts[tid] for tid in seen_ids], dtype=selected.dtype)
                    selected = selected - mx.array(fp, dtype=selected.dtype) * cnt_arr
                next_token_logits = next_token_logits.at[idx_arr].add(selected - orig_selected)

        # Greedy path when temperature == 0 (avoids division by zero and PRNG work)
        temp_val = float(temperature.item()) if isinstance(temperature, mx.array) else float(temperature)
        if temp_val < 0.0:
            raise ValueError(f"temperature must be >= 0, got {temp_val}")
        if temp_val == 0.0:
            return mx.argmax(next_token_logits, axis=-1)

        # Apply temperature
        if temp_val != 1.0:
            next_token_logits = next_token_logits / mx.array(temp_val, dtype=next_token_logits.dtype)

        neg_inf = mx.full(next_token_logits.shape, -mx.inf, dtype=next_token_logits.dtype)

        # Apply top-k filtering (preserves ties at the k-th largest logit)
        if top_k is not None:
            k_val = int(top_k.item()) if isinstance(top_k, mx.array) else int(top_k)
            if k_val > 0 and k_val < next_token_logits.shape[-1]:
                topk_values = mx.topk(next_token_logits, k=k_val)
                kth_value = mx.min(topk_values)
                mask = next_token_logits >= kth_value
                next_token_logits = mx.where(mask, next_token_logits, neg_inf)

        # Apply top-p (nucleus) filtering only when explicitly requested (< 1.0)
        if top_p is not None:
            top_p_val = float(top_p.item()) if isinstance(top_p, mx.array) else float(top_p)
            if top_p_val < 1.0:
                sorted_indices = mx.argsort(next_token_logits)[::-1]
                sorted_logits = mx.take(next_token_logits, sorted_indices)
                sorted_probs = mx.softmax(sorted_logits, axis=-1)
                cumulative_probs = mx.cumsum(sorted_probs, axis=-1)

                top_p_tensor = mx.array(top_p_val, dtype=sorted_probs.dtype)
                keep_mask_sorted = cumulative_probs <= top_p_tensor

                positions = mx.arange(keep_mask_sorted.shape[0])
                first_position = positions == 0
                keep_mask_sorted = mx.where(
                    first_position,
                    mx.ones_like(keep_mask_sorted),
                    keep_mask_sorted
                )

                keep_count = mx.sum(keep_mask_sorted)
                keep_count = mx.maximum(keep_count, mx.ones_like(keep_count))
                last_index = keep_count - mx.ones_like(keep_count)

                threshold = mx.take(sorted_logits, last_index)
                mask = next_token_logits >= threshold
                next_token_logits = mx.where(mask, next_token_logits, neg_inf)

        # Sample directly from unnormalized logits via Gumbel-max (no softmax/log round-trip)
        next_token = mx.random.categorical(next_token_logits)

        return next_token

    def stream_generate(
            self,
            prompt_ids: List[int],
            max_tokens: int = 100,
            temperature: float = 1.0,
            top_k: Optional[int] = None,
            top_p: Optional[float] = None,
            stop_tokens: Optional[List[int]] = None,
            *,
            repetition_penalty: float = 1.0,
            presence_penalty: float = 0.0,
            frequency_penalty: float = 0.0,
    ) -> Iterator[int]:
        """Yield newly generated token IDs one by one until ``max_tokens`` or EOG stop."""
        self.reset_state()

        prompt_tokens = self._prepare_prompt(prompt_ids)
        current_ids = mx.array(prompt_tokens, dtype=mx.int32).reshape(1, -1)

        effective_stop = (
            {int(t) for t in stop_tokens}
            if stop_tokens is not None
            else set(self.eos_token_ids)
        )
        track_counts = (
            repetition_penalty != 1.0 or presence_penalty != 0.0 or frequency_penalty != 0.0
        )
        token_counts: dict[int, int] = {}

        for _ in range(max_tokens):
            next_token = self.generate_next_token(
                current_ids,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                token_counts=token_counts if track_counts else None,
            )
            token_id = int(next_token.item())
            if track_counts:
                token_counts[token_id] = token_counts.get(token_id, 0) + 1
            yield token_id
            if token_id in effective_stop:
                break
            current_ids = mx.reshape(next_token, (1, 1))

    def generate(
            self,
            prompt_ids: List[int],
            max_tokens: int = 100,
            temperature: float = 1.0,
            top_k: Optional[int] = None,
            top_p: Optional[float] = None,
            stop_tokens: Optional[List[int]] = None,
            *,
            repetition_penalty: float = 1.0,
            presence_penalty: float = 0.0,
            frequency_penalty: float = 0.0,
    ) -> List[int]:
        """
        Generate tokens autoregressively.

        Args:
            prompt_ids: Input prompt token IDs
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling threshold
            stop_tokens: List of token IDs to stop on (defaults to full checkpoint EOG set)

        Returns:
            List of generated token IDs (including prompt)
        """
        prompt_tokens = self._prepare_prompt(prompt_ids)
        generated = list(prompt_tokens)
        for token_id in self.stream_generate(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_tokens=stop_tokens,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        ):
            generated.append(token_id)
        return generated

    def get_model_info(self) -> dict:
        """
        Get information about the model structure.

        Returns:
            Dictionary with model info including config values
        """
        return {
            'model_path': str(self.model_path),
            'embedding_dim': self.embedding_dim,
            'num_heads': self.num_heads,
            'num_blocks': self.num_blocks,
            'vocab_size': self.vocab_size,
            'qk_dim': self.config['qk_dim'],
            'v_dim': self.config['v_dim'],
            'chunk_size': self.config.get('chunk_size', 64),
            'gate_soft_cap': self.config['gate_soft_cap'],
            'output_logit_soft_cap': self.output_logit_soft_cap,
            'total_blocks': len(self.model.blocks),
            'block_types': [
                self.wiring.get_block_info(i)['type']
                for i in range(self.num_blocks)
            ],
            'has_embedding': self.wiring.structure['has_embedding'],
            'has_out_norm': self.wiring.structure['has_out_norm'],
            'has_lm_head': self.wiring.structure['has_lm_head'],
            'pad_token_id': self.pad_token_id,
            'bos_token_id': self.bos_token_id,
            'eos_token_id': self.eos_token_id,
            'eos_token_ids': sorted(self.eos_token_ids),
            'force_bos_token_insert': self.force_bos_token_insert,
            'add_eos_token': self.add_eos_token,
            'has_chat_template': self.tokenizer_settings.has_chat_template,
        }

    def _prepare_prompt(self, prompt_ids) -> List[int]:
        """Normalize prompt IDs and enforce checkpoint BOS/EOS prefix/suffix rules."""
        if prompt_ids is None:
            tokens: List[int] = []
        elif hasattr(prompt_ids, "tolist"):
            tokens = prompt_ids.tolist()
        else:
            tokens = list(prompt_ids)

        tokens = [int(t) for t in tokens]

        if not tokens and self.bos_token_id is not None:
            tokens = [int(self.bos_token_id)]
        elif (
            tokens
            and self.force_bos_token_insert
            and self.bos_token_id is not None
            and tokens[0] != int(self.bos_token_id)
        ):
            tokens = [int(self.bos_token_id)] + tokens

        if (
            tokens
            and getattr(self, "add_eos_token", False)
            and self.eos_token_id is not None
            and tokens[-1] != int(self.eos_token_id)
        ):
            tokens = tokens + [int(self.eos_token_id)]

        if not tokens:
            raise ValueError(
                "Prompt is empty and no BOS token was available in checkpoint config."
            )

        return tokens
