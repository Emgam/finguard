"""The release check leaves the pipeline outputs it rewrites as they were (DVC records them, and the baseline
protects validation_results.csv), and its record names what it put back."""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("release_check", ROOT / "tools" / "release_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_snapshot_restore_puts_bytes_back(tmp_path, monkeypatch):
    rc = _module()
    monkeypatch.setattr(rc, "ROOT", tmp_path)
    a, b = tmp_path / "a.csv", tmp_path / "b.json"
    a.write_bytes(b"x,y\n1,2\n")
    b.write_bytes(b'{"run_at": "earlier"}\n')
    saved = rc.snapshot([a, b, tmp_path / "absent.json"])
    a.write_bytes(b"x,y\r\n1,2\r\n")                       # what a Windows rerun wrote
    assert rc.restore(saved) == ["a.csv"]
    assert a.read_bytes() == b"x,y\n1,2\n" and not (tmp_path / "absent.json").exists()


def test_validation_results_are_written_with_lf(tmp_path):
    out = tmp_path / "v.csv"
    pd.DataFrame({"check": ["a"], "status": ["PASS"]}).to_csv(out, index=False, lineterminator="\n")
    assert b"\r" not in out.read_bytes()
    src = (ROOT / "src" / "finguard" / "data" / "validate.py").read_text(encoding="utf-8")
    assert 'lineterminator="\\n"' in src
