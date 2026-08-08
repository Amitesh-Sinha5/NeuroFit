"""Pytest configuration.

Puts the project root on ``sys.path`` explicitly rather than relying on
pytest's rootdir inference, so the suite runs the same way from any
working directory and under any invocation style.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
