"""Shared test setup.

The pipeline step scripts (step1, step4) and the dashboard builder have a main()
guard, so their functions are imported directly. Steps 2 and 3 and the RQ
scripts are notebook-style scripts that run on import; for those,
load_functions() compiles only the named functions from the file, so the tests
check the exact code the scripts use without running the whole script.
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
for sub in ["src/pipeline", "src/dashboard"]:
    sys.path.insert(0, str(ROOT / sub))

PROCESSED = ROOT / "data" / "processed"
DASHBOARD = ROOT / "data" / "dashboard"


def load_functions(relpath: str, *names: str) -> dict:
    """Compile only the named top-level functions from a script."""
    tree = ast.parse((ROOT / relpath).read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in keep}
    assert not missing, f"functions not found in {relpath}: {missing}"
    ns = {"np": np, "pd": pd, "stats": stats}
    exec(compile(ast.Module(body=keep, type_ignores=[]), relpath, "exec"), ns)
    return ns


@pytest.fixture(scope="session")
def model_data() -> pd.DataFrame:
    path = PROCESSED / "model_data.csv"
    if not path.exists():
        pytest.skip("data/processed/model_data.csv not found")
    return pd.read_csv(path, dtype={"din8": str},
                       parse_dates=["created_date", "actual_start_date", "actual_end_date"])


def load_constants(relpath: str, *names: str) -> dict:
    """Read literal constants (lists, numbers, strings) assigned at the top of a script."""
    tree = ast.parse((ROOT / relpath).read_text())
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if n.targets[0].id in names:
                out[n.targets[0].id] = ast.literal_eval(n.value)
    assert set(names) <= set(out), f"constants not found in {relpath}: {set(names) - set(out)}"
    return out
