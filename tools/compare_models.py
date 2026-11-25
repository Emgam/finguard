"""Compare two LightGBM model folders (model.txt + preds.npz) without reading any label.

    python tools\\compare_models.py FOLDER_A FOLDER_B

Each folder holds a model.txt and, optionally, the preds.npz written next to it by phase2.
The model file is split into its sections and each is compared:

  header       version, objective, feature names, feature ranges, tree sizes
  trees        every split and leaf value (this is the model itself)
  importances  feature importance counts
  parameters   the training parameters LightGBM writes at the end; this block lists every
               parameter the installed LightGBM version knows, so it changes between versions
  trailer      pandas_categorical

Then the saved raw scores of both months are compared (largest absolute difference).
Nothing is written; exit code 0 when the trees are identical, 1 otherwise.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np


def sections(text: str) -> dict[str, list[str]]:
    lines = text.splitlines()
    out = {"header": [], "trees": [], "importances": [], "parameters": [], "trailer": []}
    part = "header"
    for line in lines:
        if part == "header" and line.startswith("Tree="):
            part = "trees"
        elif line == "feature_importances:":
            part = "importances"
        elif line == "parameters:":
            part = "parameters"
        elif line.startswith("pandas_categorical"):
            part = "trailer"
        out[part].append(line)
    return out


def first_difference(a: list[str], b: list[str]) -> str:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"line {i + 1}: {x[:90]!r} vs {y[:90]!r}"
    return f"one is longer ({len(a)} vs {len(b)} lines)"


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    a_txt, b_txt = (a_dir / "model.txt").read_bytes(), (b_dir / "model.txt").read_bytes()
    print(f"A {a_dir / 'model.txt'}  sha256 {hashlib.sha256(a_txt).hexdigest()[:16]}...  {len(a_txt):,} bytes")
    print(f"B {b_dir / 'model.txt'}  sha256 {hashlib.sha256(b_txt).hexdigest()[:16]}...  {len(b_txt):,} bytes")
    if a_txt == b_txt:
        print("model files are byte-identical")
    sa = sections(a_txt.decode("utf-8", errors="replace"))
    sb = sections(b_txt.decode("utf-8", errors="replace"))
    trees_same = sa["trees"] == sb["trees"]
    print(f"\ntrees: {sum(l.startswith('Tree=') for l in sa['trees'])} vs {sum(l.startswith('Tree=') for l in sb['trees'])}")
    for name in ("header", "trees", "importances", "parameters", "trailer"):
        same = sa[name] == sb[name]
        print(f"  {name:<12} {'identical' if same else 'DIFFERENT: ' + first_difference(sa[name], sb[name])}")
    if sa["parameters"] != sb["parameters"]:
        only_a = [l for l in sa["parameters"] if l not in sb["parameters"]]
        only_b = [l for l in sb["parameters"] if l not in sa["parameters"]]
        print(f"\nparameter lines only in A ({len(only_a)}): {only_a[:12]}")
        print(f"parameter lines only in B ({len(only_b)}): {only_b[:12]}")
    if sa["header"] != sb["header"]:
        ka = {l.split('=', 1)[0] for l in sa["header"]} ; kb = {l.split('=', 1)[0] for l in sb["header"]}
        diff = sorted(k for k in ka | kb if [l for l in sa["header"] if l.startswith(k + "=") or l == k]
                      != [l for l in sb["header"] if l.startswith(k + "=") or l == k])
        print(f"header entries that differ: {diff}")

    pa, pb = a_dir / "preds.npz", b_dir / "preds.npz"
    if pa.exists() and pb.exists():
        with np.load(pa) as za, np.load(pb) as zb:
            print("\nsaved raw scores (no labels read):")
            for part in ("valid", "test"):
                if f"{part}_raw" in za.files and f"{part}_raw" in zb.files:
                    same_rows = np.array_equal(za[f"{part}_idx"], zb[f"{part}_idx"])
                    d = float(np.max(np.abs(za[f"{part}_raw"] - zb[f"{part}_raw"]))) if same_rows else float("nan")
                    print(f"  {part:<5} rows identical: {same_rows}; largest |score difference| = {d:.3g}")
    else:
        print("\n(preds.npz missing in one folder: scores not compared)")
    print("\nVERDICT:", "same trees" + ("" if sa["parameters"] == sb["parameters"] else
                                         ", only the parameter block differs") if trees_same else "the trees differ")
    return 0 if trees_same else 1


if __name__ == "__main__":
    sys.exit(main())