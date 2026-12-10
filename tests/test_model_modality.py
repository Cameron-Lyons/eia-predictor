"""Fail when a modality-named model script loads the other modality's data.

Past mistake: commit fc615c0 ("refactored forecast_days") replaced wind_model.py's
final_wind.csv / DATE loading with a copy of solar_model's final_solar.csv /
LST_DATE block, while still saving wind_lstm.bin / wind_ff.bin. Later
"fixed wind names" only renamed the torch Module variables and missed it.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

# (script_glob_stem, required_data_token, forbidden_data_token)
MODALITY_PAIRS = (
    ("wind_model.py", "final_wind", "final_solar"),
    ("solar_model.py", "final_solar", "final_wind"),
    ("sine_model_wind.py", "final_wind", "final_solar"),
    ("sine_model_solar.py", "final_solar", "final_wind"),
)


class TestModelModality(unittest.TestCase):
    def test_model_scripts_load_matching_modality(self) -> None:
        for filename, required, forbidden in MODALITY_PAIRS:
            path = SCRIPTS / filename
            self.assertTrue(path.is_file(), f"missing {path}")
            source = path.read_text(encoding="utf-8")
            self.assertRegex(
                source,
                re.compile(re.escape(required)),
                f"{filename} must load {required} data "
                f"(do not copy-paste the other modality's read_csv path)",
            )
            self.assertNotRegex(
                source,
                re.compile(re.escape(forbidden)),
                f"{filename} must not reference {forbidden}; "
                f"that copy-paste bug trained/saved the wrong modality",
            )


if __name__ == "__main__":
    unittest.main()
