#!/usr/bin/env python3
"""xLSTM Text Generation CLI wrapper (delegates to ``xlstm_metal.cli.generate_main``)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from xlstm_metal.cli import generate_main as main

if __name__ == "__main__":
    main()
