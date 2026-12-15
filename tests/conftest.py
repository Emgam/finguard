"""Test-wide isolation: stage fingerprints go to a temporary folder, and no baseline manifest of the
working copy is consulted unless a test installs one (``finguard.fingerprint``)."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_fingerprints(tmp_path, monkeypatch):
    from finguard import fingerprint as FP
    monkeypatch.setattr(FP, "FINGERPRINT_DIR", tmp_path / "_fingerprints")
    monkeypatch.setattr(FP, "protected_files", lambda: {})
    monkeypatch.delenv("FINGUARD_REPRODUCE", raising=False)
    FP._HASH_CACHE.clear()
    yield
