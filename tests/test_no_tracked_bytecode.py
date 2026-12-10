"""Fail if compiled Python bytecode is tracked in git.

Past mistake: scripts/__pycache__/ftp_walk.cpython-39.pyc was committed in
the initial import (0564e70) and stayed tracked for years. .gitignore is the
primary guard; this check catches a force-add or missing ignore rule.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestNoTrackedBytecode(unittest.TestCase):
    def test_no_pyc_or_pycache_tracked(self) -> None:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.pyc", "*.pyo", "*__pycache__*"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
        )
        tracked = [p for p in result.stdout.decode().split("\0") if p]
        self.assertEqual(
            tracked,
            [],
            "Tracked bytecode found (add to .gitignore and git rm --cached): "
            + ", ".join(tracked),
        )


if __name__ == "__main__":
    unittest.main()
