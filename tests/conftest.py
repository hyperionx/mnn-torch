"""Make the out-of-package trees importable by the tests.

The delay instrument and the frozen-replay runner are argparse programs, not library
modules: nothing under ``src/`` imports them, and they were in the package only because
the tests reached them by import. They now live in ``tools/`` with the other scripts,
so the tests that check them -- the estimator-parity suite and the output-path guard --
get that directory on the path here rather than each inserting it themselves.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))          # Plotting/ lives at the root
