"""Put protected files back exactly as the baseline manifest recorded them. Dry run unless --apply.

    python tools\\restore_baseline.py                      # plan: what is missing or changed, and where an exact copy is
    python tools\\restore_baseline.py --apply              # restore those copies (current versions are backed up first)
    python tools\\restore_baseline.py --search D:\\backup   # also search another folder (repeatable)

A file is restored ONLY from a copy whose SHA-256 equals the one in
reports/audit/baseline_manifest.json. Places searched, in this order:

  1. the current file with its line endings converted (CRLF <-> LF): text files rewritten by Git or
     by Python on Windows keep their content but change their bytes;
  2. Git: the committed (HEAD) and staged versions of the file, with both line endings;
  3. the local DVC cache (.dvc/cache): `dvc commit` copied every cached output there;
  4. any folder given with --search.

Before a file is overwritten, its current version is copied to a backup folder next to the project
(finguard-replaced-<date-time>). Nothing is deleted, and no file outside the manifest is touched.
Exit code: 0 when every missing or changed file has an exact copy, 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def line_ending_variants(data: bytes):
    lf = data.replace(b"\r\n", b"\n")
    yield "line endings LF", lf
    yield "line endings CRLF", lf.replace(b"\n", b"\r\n")


def git_versions(root: Path, rel: str):
    for label, spec in (("Git HEAD", f"HEAD:{rel}"), ("Git index", f":{rel}")):
        try:
            p = subprocess.run(["git", "show", spec], cwd=root, capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return
        if p.returncode == 0:
            yield label, p.stdout
            for sub, data in line_ending_variants(p.stdout):
                yield f"{label}, {sub}", data


def files_by_size(dirs: list[Path], sizes: set[int]) -> dict[int, list[Path]]:
    out: dict[int, list[Path]] = {}
    for d in dirs:
        if not d.exists():
            continue
        for dirpath, _, names in os.walk(d):
            for n in names:
                p = Path(dirpath) / n
                try:
                    s = p.stat().st_size
                except OSError:
                    continue
                if s in sizes:
                    out.setdefault(s, []).append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="project folder")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--search", type=Path, action="append", default=[], help="another folder to search")
    ap.add_argument("--apply", action="store_true", help="restore the exact copies found")
    a = ap.parse_args()
    root = a.root.resolve()
    manifest = a.manifest or root / "reports" / "audit" / "baseline_manifest.json"
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]

    todo = []
    for rel, rec in files.items():
        p = root / rel
        if not p.is_file():
            todo.append((rel, rec, "missing"))
        elif sha256_file(p) != rec["sha256"]:
            todo.append((rel, rec, "changed"))
    print(f"manifest {manifest}: {len(files)} files, {len(todo)} missing or changed")
    if not todo:
        print("nothing to restore")
        return 0

    search_dirs = [root / ".dvc" / "cache"] + [d.resolve() for d in a.search]
    by_size = files_by_size(search_dirs, {rec["bytes"] for _, rec, _ in todo})
    plan = []
    for rel, rec, state in todo:
        want, found = rec["sha256"], None
        p = root / rel
        if p.is_file():
            for label, data in line_ending_variants(p.read_bytes()):
                if sha256_bytes(data) == want:
                    found = (f"current file, {label}", data, None)
                    break
        if found is None:
            for label, data in git_versions(root, rel):
                if sha256_bytes(data) == want:
                    found = (label, data, None)
                    break
        if found is None:
            for cand in by_size.get(rec["bytes"], []):
                if cand.resolve() != p.resolve() and sha256_file(cand) == want:
                    found = (str(cand), None, cand)
                    break
        plan.append((rel, state, found))

    ok = [x for x in plan if x[2] is not None]
    lost = [x for x in plan if x[2] is None]
    for rel, state, found in plan:
        print(f"  {state:<8} {rel}\n           -> {'exact copy: ' + found[0] if found else 'NO EXACT COPY FOUND'}")
    print(f"\n{len(ok)} can be restored exactly, {len(lost)} have no exact copy")

    if not a.apply:
        print("dry run: nothing changed. Re-run with --apply to restore the exact copies.")
        return 0 if not lost else 1

    backup = root.parent / f"finguard-replaced-{time.strftime('%Y%m%d-%H%M%S')}"
    for rel, state, (label, data, src) in ok:
        dest = root / rel
        if dest.exists():
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, backup / rel)
            os.chmod(dest, stat.S_IREAD | stat.S_IWRITE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:
            dest.write_bytes(data)
        else:
            shutil.copyfile(src, dest)
            os.chmod(dest, stat.S_IREAD | stat.S_IWRITE)
        if sha256_file(dest) != files[rel]["sha256"]:
            print(f"  ERROR: {rel} does not match after copying")
            return 2
        print(f"  restored {rel}")
    if backup.exists():
        print(f"previous versions of overwritten files: {backup}")
    print("now run: python -m finguard.baseline check   and   python -m finguard.baseline models")
    return 0 if not lost else 1


if __name__ == "__main__":
    sys.exit(main())