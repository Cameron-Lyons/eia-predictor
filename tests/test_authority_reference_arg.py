"""Fail when power_plant_data ignores its authority_reference argument.

Past mistake: from the initial import, power_plant_data(authority_reference)
accepted a path (and CLI/DVC passed data/balancing_authority_reference.csv)
but always read the hardcoded 'data/balancing_authority_reference.csv'.
Path churn around that CSV (844d6b7 / 6e83ade / 9c7db1c) made the unused
parameter easy to miss.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "get_power_plant_data.py"


class TestAuthorityReferenceArg(unittest.TestCase):
    def test_power_plant_data_reads_authority_reference_parameter(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(SCRIPT))

        fn = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "power_plant_data":
                fn = node
                break
        self.assertIsNotNone(fn, "power_plant_data() must exist")

        param_names = [arg.arg for arg in fn.args.args]
        self.assertIn(
            "authority_reference",
            param_names,
            "power_plant_data must take authority_reference",
        )

        reads_param = False
        hardcoded = False
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            # pd.read_csv(...)
            func = node.func
            is_read_csv = (
                isinstance(func, ast.Attribute)
                and func.attr == "read_csv"
            )
            if not is_read_csv or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Name) and first.id == "authority_reference":
                reads_param = True
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                if "balancing_authority_reference" in first.value:
                    hardcoded = True

        self.assertTrue(
            reads_param,
            "power_plant_data must call pd.read_csv(authority_reference); "
            "do not hardcode the CSV path while ignoring the argument "
            "(DVC/CLI already pass the path)",
        )
        self.assertFalse(
            hardcoded,
            "power_plant_data must not hardcode balancing_authority_reference.csv "
            "inside the function body",
        )


if __name__ == "__main__":
    unittest.main()
