"""Command-line entry points for xLSTM-Metal (generate, serve, info)."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from typing import Optional, Sequence

from xlstm_metal import __version__


def _build_generate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="xLSTM Text Generation Runner")
    parser.add_argument("--model", "-m", required=True, help="Model path or HuggingFace model ID")
    parser.add_argument("--prompt", "-p", help="Input prompt")
    parser.add_argument("--max-tokens", type=int, default=50, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, help="Nucleus sampling")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--show-wiring", action="store_true", help="Print wiring diagram (debug)")
    parser.add_argument(
        "--wiring-style",
        choices=["unicode", "ascii"],
        default="unicode",
        help="Diagram style when using --show-wiring",
    )
    parser.add_argument("--info", action="store_true", help="Show model info")
    parser.add_argument(
        "--prefetch",
        choices=["background", "blocking", "none"],
        default="background",
        help="Parallel disk prefetch mode for cold mmap pages (default: background)",
    )
    parser.add_argument(
        "--load-workers",
        type=int,
        default=None,
        help="Worker threads for divide-and-conquer safetensors ingestion (default: auto)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream decoded tokens incrementally via the checkpoint streaming detokenizer",
    )
    parser.add_argument(
        "--stop-token-ids",
        type=int,
        nargs="+",
        default=None,
        help="Explicit stop token IDs overriding checkpoint EOG set (e.g. --stop-token-ids 0)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Multiplicative penalty for repeated generated tokens (1.0 disables)",
    )
    return parser


def generate_main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry point for ``xlstm-generate`` and ``generate.py``."""
    parser = _build_generate_parser()
    args = parser.parse_args(argv)

    if not args.interactive and not args.prompt and not args.info:
        parser.error("Must provide --prompt, --interactive, or --info")

    from xlstm_metal.mlx_jit.generate import xLSTMRunner
    from xlstm_metal.mlx_jit.tokenizer import TokenizerBlock, TokenizerConfig

    print(f"Loading model: {args.model}")
    runner = xLSTMRunner(
        args.model,
        show_wiring=args.show_wiring,
        wiring_style=args.wiring_style,
        load_weights=not args.info,
        prefetch=args.prefetch,
        max_workers=args.load_workers,
    )

    try:
        if args.info:
            info = runner.get_model_info()
            print("\nModel info:")
            print(f"  Blocks: {info['num_blocks']}")
            print(f"  Embedding dim: {info['embedding_dim']}")
            print(f"  Vocab size: {info['vocab_size']}")
            print(f"  Heads: {info['num_heads']}")
            print(f"  Chunk size: {info['chunk_size']}")
            print(f"  BOS / PAD token IDs: {info['bos_token_id']} / {info['pad_token_id']}")
            print(f"  Stop tokens (EOG): {info['eos_token_ids']}")
            print(f"  Chat template: {'yes' if info['has_chat_template'] else 'no'}")
            return

        tokenizer_config = TokenizerConfig(model_path=args.model)
        tokenizer = TokenizerBlock(tokenizer_config)

        def _run_once(prompt_text: str) -> None:
            prompt_ids = tokenizer.encode(prompt_text).tolist()
            if args.stream:
                detok = tokenizer.make_detokenizer(skip_special_tokens=True)
                sys.stdout.write(prompt_text)
                sys.stdout.flush()
                for tid in runner.stream_generate(
                    prompt_ids,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    stop_tokens=args.stop_token_ids,
                    repetition_penalty=args.repetition_penalty,
                ):
                    detok.add_token(tid)
                    seg = detok.last_segment
                    if seg:
                        sys.stdout.write(seg)
                        sys.stdout.flush()
                detok.finalize()
                seg = detok.last_segment
                if seg:
                    sys.stdout.write(seg)
                sys.stdout.write("\n")
                sys.stdout.flush()
            else:
                generated_ids = runner.generate(
                    prompt_ids,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    stop_tokens=args.stop_token_ids,
                    repetition_penalty=args.repetition_penalty,
                )
                output = tokenizer.decode(generated_ids)
                print(output)

        if args.interactive:
            print("Interactive mode (Ctrl+C to exit)")
            while True:
                prompt = input("\n> ").strip()
                if not prompt:
                    continue
                if args.stream:
                    sys.stdout.write("Generated: ")
                    sys.stdout.flush()
                    _run_once(prompt)
                else:
                    prompt_ids = tokenizer.encode(prompt).tolist()
                    generated_ids = runner.generate(
                        prompt_ids,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        stop_tokens=args.stop_token_ids,
                        repetition_penalty=args.repetition_penalty,
                    )
                    output = tokenizer.decode(generated_ids)
                    print(f"Generated: {output}")
        else:
            _run_once(args.prompt)
    finally:
        runner.close()


def _build_serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible HTTP/SSE API server for xLSTM-Metal"
    )
    parser.add_argument("--model", "-m", required=True, help="Local checkpoint directory path")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", "-p", type=int, default=8080, help="Listen port (default: 8080)")
    parser.add_argument(
        "--model-id",
        default=None,
        help="Public model ID returned by /v1/models (default: model directory name)",
    )
    parser.add_argument(
        "--chat-template",
        default=None,
        help="Optional path to a Jinja2 chat template file (.jinja) overriding checkpoint template",
    )
    parser.add_argument(
        "--prefetch",
        choices=["background", "blocking", "none"],
        default="background",
        help="Parallel disk prefetch mode for cold mmap pages (default: background)",
    )
    parser.add_argument(
        "--load-workers",
        type=int,
        default=None,
        help="Worker threads for divide-and-conquer safetensors ingestion (default: auto)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Default max_tokens when omitted by client (default: 512)",
    )
    parser.add_argument(
        "--max-tokens-cap",
        type=int,
        default=None,
        help="Optional hard upper bound on client max_tokens / max_completion_tokens",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Default multiplicative repetition penalty when omitted by client (default: 1.0)",
    )
    parser.add_argument(
        "--stop",
        action="append",
        default=[],
        help="Additional server-side stop string (repeatable, e.g. --stop '\\nUser:')",
    )
    parser.add_argument(
        "--stop-token-ids",
        type=int,
        nargs="+",
        default=None,
        help="Explicit stop token IDs overriding checkpoint EOG set (e.g. --stop-token-ids 0)",
    )
    parser.add_argument(
        "--cache-sessions",
        type=int,
        default=2,
        help="Number of recurrent (C, n, m) prefix states cached in RAM (default: 2)",
    )
    parser.add_argument(
        "--cors-origin",
        default="*",
        help="Access-Control-Allow-Origin header value (default: *)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO)",
    )
    return parser


def serve_main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry point for ``xlstm-serve`` and ``serve.py``."""
    parser = _build_serve_parser()
    args = parser.parse_args(argv)

    from xlstm_metal.mlx_jit.server import ServerConfig, xLSTMOpenAIServer

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = ServerConfig(
        model_path=args.model,
        host=args.host,
        port=args.port,
        model_id=args.model_id,
        chat_template_path=args.chat_template,
        prefetch=args.prefetch,
        max_workers=args.load_workers,
        default_max_tokens=args.max_tokens,
        max_tokens_cap=args.max_tokens_cap,
        default_repetition_penalty=args.repetition_penalty,
        extra_stop_strings=args.stop,
        stop_token_ids=args.stop_token_ids,
        cache_sessions=args.cache_sessions,
        cors_origin=args.cors_origin,
    )
    server = xLSTMOpenAIServer.from_config(cfg)

    def _handle_signal(signum, _frame):
        logging.getLogger("xlstm_metal.server").info("Received signal %s; shutting down...", signum)
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_signal)

    print(f"xLSTM-Metal OpenAI API server listening on {server.base_url}", flush=True)
    print(f"  Model ID:      {server.engine.model_id}", flush=True)
    print(f"  Stop tokens:   {sorted(server.engine.stop_token_ids)}", flush=True)
    print(
        f"  Chat template: {'yes' if server.engine.has_chat_template else 'no (plain transcript)'}",
        flush=True,
    )
    print(
        "  Endpoints:     GET /v1/models, POST /v1/chat/completions, POST /v1/completions, GET /health",
        flush=True,
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


def _print_root_help() -> None:
    print(
        f"""xlstm-metal {__version__} — High-performance xLSTM for Apple Silicon (MLX + Metal)

Usage:
  xlstm-metal <command> [options]

Commands:
  serve [args...]      Start the OpenAI-compatible HTTP/SSE API server
  generate [args...]   Run text generation or interactive CLI
  info [args...]       Inspect checkpoint architecture & EOG tokens (header-only)

Options:
  -h, --help           Show this help message and exit
  -V, --version        Show installed xlstm-metal version and exit

Examples:
  xlstm-metal info --model ./xlstm_7b_model
  xlstm-metal generate --model ./xlstm_7b_model --prompt "The capital of France is" --stream
  xlstm-metal serve --model ./xlstm_7b_model --port 8080 --max-tokens-cap 512 --repetition-penalty 1.15
"""
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Unified entry point for the ``xlstm-metal`` console script."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        _print_root_help()
        return
    if args[0] in ("-V", "--version", "version"):
        print(f"xlstm-metal {__version__}")
        return

    cmd, rest = args[0], args[1:]
    if cmd == "serve":
        serve_main(rest)
    elif cmd == "generate":
        generate_main(rest)
    elif cmd == "info":
        generate_main(rest if "--info" in rest else ["--info", *rest])
    else:
        print(f"Unknown command: {cmd}\n", file=sys.stderr)
        _print_root_help()
        raise SystemExit(2)


__all__ = ["main", "generate_main", "serve_main"]
