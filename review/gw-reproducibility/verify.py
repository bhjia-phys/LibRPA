"""Validate the archived summaries. No MPI build or calculation is performed."""
from itertools import combinations
from pathlib import Path
import json

here = Path(__file__).resolve().parent
k333 = json.loads((here / "si-k333.json").read_text())
k444 = json.loads((here / "si-k444.json").read_text())
rows = k444["runs"]
ref = rows[k444["reference"]]
assert len(k333["layouts"]) == 7
assert all(v["repeats"] >= 2 and len(v["matching"]) == v["files"] == 5
           for v in k333["layouts"].values())
print("k333: 7 layouts with matching same-layout repeats")
print("k333: maximum cross-layout mesh delta (eV)", k333["cross_layout"]["mesh_eV"][0])

def subset(prefix):
    return [v for k, v in rows.items() if k.startswith(prefix + "/")]

def layout(row):
    return row["ranks"], row["threads"], row["mkl"]

assert len(ref["sha256"]) == 5
final = subset("limit")
assert {layout(row) for row in final} == {
    (1, 4, 1), (2, 2, 1), (4, 1, 1), (4, 1, 2), (4, 2, 2)
}
assert len(final) == 6 and len({r["binary_sha"] for r in final}) == 1
for row in final:
    assert row["max_eV"] == {"mesh": 0, "path": 0}
    assert row["sha256"] == ref["sha256"]
pairs = list(combinations(final, 2))
assert len(pairs) == 15 and all(a["sha256"] == b["sha256"] for a, b in pairs)
print("k444: 6 runs, 5 layouts, 15/15 pairs and all 5 reference hashes match")
control = subset("zero")
assert len({r["binary_sha"] for r in control}) == 1
aa, bb = [r for r in control if layout(r) == (4, 1, 2)]
assert aa["sha256"] == bb["sha256"] != ref["sha256"]
assert aa["max_eV"] == bb["max_eV"] and aa["max_eV"]["path"] > 0
for r in control:
    if r["mkl"] == 1:
        assert r["sha256"] == ref["sha256"]
print("k444: unguarded MKL=2 repeats agree, path delta (eV)", aa["max_eV"]["path"])
