#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE API server CLI for xLSTM-Metal.

Examples
--------
Start the server on localhost:8080:
  $ python3 serve.py --model xlstm_7b_model --port 8080

Connect with curl or any OpenAI SDK / chat client (Open WebUI, Continue, etc.):
  $ curl http://127.0.0.1:8080/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{"model":"xlstm_7b_model","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from xlstm_metal.mlx_jit.server import ServerConfig, xLSTMOpenAIServer


def main() -> None:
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

    args = parser.parse_args()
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
    print(f"  Chat template: {'yes' if server.engine.has_chat_template else 'no (plain transcript)'}", flush=True)
    print(f"  Endpoints:     GET /v1/models, POST /v1/chat/completions, POST /v1/completions, GET /health", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
