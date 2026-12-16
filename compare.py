"""Compare the full rerun with the archived CSV tables."""

import csv
import math, json
import sys
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(a, b):
    if a == b:
        return True
    if a.startswith("[[") and b.startswith("[["):
        import numpy as np
        return np.allclose(json.loads(a),json.loads(b),atol=1e-6,rtol=1e-9)
    try:
        return math.isclose(float(a), float(b), abs_tol=1e-6, rel_tol=1e-9)
    except (ValueError, TypeError):
        return False


def verify(root):
    files = sorted(Path("results_final").glob("*/*.csv"))
    if len(files) != 14:
        raise ValueError("Expected 14 archived CSV files")
    count = 0
    for path in files:
        other = root / path.parent.name / path.name
        expected, actual = read(path), read(other)
        if len(expected) != len(actual):
            raise ValueError(f"Row count differs in {other}")
        for line, (a, b) in enumerate(zip(expected, actual), 2):
            if a.keys() != b.keys():
                raise ValueError(f"Columns differ in {other}")
            for key in a:
                if not equal(a[key], b[key]):
                    raise ValueError(f"{other}:{line} {key}: {a[key]} vs {b[key]}")
        count += len(expected)
        print("OK", path, len(expected))
    print(f"Verified {len(files)} tables and {count} rows")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "reproduced/all"))
