#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE API server CLI wrapper (delegates to ``xlstm_metal.cli.serve_main``)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from xlstm_metal.cli import serve_main as main

if __name__ == "__main__":
    main()
