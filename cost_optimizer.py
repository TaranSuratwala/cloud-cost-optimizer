"""Thin CLI entry point for Cloud Cost Optimizer."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    src_dir = Path(__file__).resolve().parent / "src"
    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def main() -> int:
    """Delegate execution to `cco.cli.main`."""
    _ensure_src_on_path()
    from cco.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
