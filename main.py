#!/usr/bin/env python3
"""Entry point: `python3 main.py demo` (see README for all commands)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rbac_kb.cli import main

if __name__ == "__main__":
    sys.exit(main())
