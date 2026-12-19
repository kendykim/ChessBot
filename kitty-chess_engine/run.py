"""Run Kitty Chess directly from a source checkout without installing it."""

from pathlib import Path
import sys


SOURCE = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SOURCE))

from kitty_chess.cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

