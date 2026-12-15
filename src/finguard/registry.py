"""Model registry with champion / challenger aliases (Project Report v3.0, section 9).

File-based by default (``artifacts/registry.json``): each entry records the model file's
SHA-256, the data manifest's SHA-256, a code fingerprint (Git commit when available, else a
hash of ``src/``), parameters, metrics, the gate report and (entries made from P0 on) the Python
environment: version, model-affecting library versions and LightGBM threads. Promotion to an
alias needs a passing gate AND a named person's approval; nothing is promoted automatically.

When MLflow is installed (``pip install -e ".[mlops]"``), ``register`` also logs the calibrated
scorer (LightGBM + isotonic calibration + frozen bands, ``finguard/mlops/scorer_model.py``) and
registers it as a version of ``finguard-fraud-scorer`` (``FINGUARD_MLFLOW_MODEL``); ``promote``
sets the same alias there, with the approver as a version tag. The store defaults to
``sqlite:///mlflow.db`` in the project (``MLFLOW_TRACKING_URI`` overrides it); see
``finguard.mlops.tracking``. ``python -m finguard.mlops track sync`` mirrors entries made before.

    python -m finguard.registry register --name lgbm_numeric
    python -m finguard.registry promote MODEL_ID --alias champion --approved-by "Full Name"
    python -m finguard.registry attest MODEL_ID --check M1 --by "Name, role" --evidence "reference"
    python -m finguard.registry rollback --alias champion --approved-by "Full Name"
    python -m finguard.registry revoke MODEL_ID --check M1 --by "Name, role" --reason "why"
    python -m finguard.registry show

Promotion to champion also refuses a model with open manual gate checks (until a named person attests
them) and a model the online scorer cannot serve (``serving.online`` false, e.g. label-history models).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from finguard import config

REGISTRY = Path(config.ROOT / "artifacts" / "registry.json")
ART = Path(config.ROOT / "artifacts" / "phase2")


def _sha(path: Path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def code_fingerprint() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True, text=True, timeout=5)
        if commit.returncode == 0 and commit.stdout.strip():
            dirty = subprocess.run(["git", "status", "--porcelain", "src"], cwd=config.ROOT, capture_output=True, text=True).stdout
            return "git:" + commit.stdout.strip()[:12] + ("+dirty" if dirty.strip() else "")
    except Exception:
        pass
    h = hashlib.sha256()
    for p in sorted(Path(config.ROOT / "src").rglob("*.py")):
        h.update(p.relative_to(config.ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return "src:" + h.hexdigest()[:12]


def load() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {"models": [], "aliases": {}, "history": []}


def save(reg: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=1, default=float), encoding="utf-8")


def register(name: str = "lgbm_numeric", gate_report: dict | None = None) -> dict:
    info = json.loads((ART / name / "info.json").read_text(encoding="utf-8"))
    model_file = ART / name / "model.txt"
    reg = load()
    sha = _sha(model_file)
    existing = next((m for m in reg["models"] if m["model_sha256"] == sha), None)
    if existing:
        if gate_report is not None:
            existing["gate"] = gate_report
            save(reg)
        return existing
    entry = {"model_id": f"{name}-v{len(reg['models']) + 1}", "name": name, "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
             "model_file": str(model_file.relative_to(config.ROOT)), "model_sha256": sha,
             "data_manifest_sha256": _sha(config.INTERIM_DIR / "manifest.json"), "code": code_fingerprint(),
             "params": {k: v for k, v in info.get("params", {}).items() if k != "metric"},
             "best_iteration": info.get("best_iteration"), "metrics": {"valid": info.get("valid"), "test": info.get("test")},
             "gate": gate_report, "environment": _environment()}
    reg["models"].append(entry)
    reg["history"].append({"event": "register", "model_id": entry["model_id"], "at": entry["registered"]})
    entry["mlflow"] = _mlflow_register(entry, model_file)
    save(reg)
    return entry


def register_package(package_dir: Path, name: str) -> dict:
    """Register a model packaged outside artifacts/phase2 (a challenger: ``finguard.challenger``).

    Same fields as ``register`` plus the bundle, the experiment run, the feature definition and the
    caveats from the package manifest. No alias is set and the champion is not touched."""
    package_dir = Path(package_dir)
    man = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    model_file = package_dir / "model.txt"
    reg = load()
    sha = _sha(model_file)
    existing = next((m for m in reg["models"] if m["model_sha256"] == sha), None)
    if existing:
        return existing
    n = sum(1 for m in reg["models"] if m.get("name") == name) + 1
    entry = {"model_id": f"{name}-v{n}", "name": name, "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
             "model_file": str(model_file.relative_to(config.ROOT)), "model_sha256": sha,
             "bundle_file": str((package_dir / "bundle.pkl").relative_to(config.ROOT)), "bundle_sha256": _sha(package_dir / "bundle.pkl"),
             "data_manifest_sha256": _sha(config.INTERIM_DIR / "manifest.json"), "code": code_fingerprint(),
             "params": man.get("params"), "best_iteration": man.get("best_iteration"), "metrics": man.get("metrics"),
             "experiment_run": man.get("experiment_run"), "features": man.get("features"), "caveats": man.get("caveats"),
             "gate": None, "environment": _environment(),
             "serving": {"online": False, "batch": True, "note": "needs label-history features: finguard.batch only"},
             "mlflow": {"status": "not registered: this scorer needs the label-history features at scoring time "
                                  "(finguard.batch), which the MLflow pyfunc wrapper of the champion does not compute"}}
    reg["models"].append(entry)
    reg["history"].append({"event": "register", "model_id": entry["model_id"], "at": entry["registered"]})
    save(reg)
    return entry


def set_challenger(model_id: str, requested_by: str) -> dict:
    """Point the ``challenger`` alias at a registered model. No gate is needed to be a challenger (that is
    what the gates are run on); the champion alias is never changed here."""
    if not requested_by or not requested_by.strip():
        raise ValueError("naming a challenger needs the name or role of the person who asks for it")
    reg = load()
    if not any(m["model_id"] == model_id for m in reg["models"]):
        raise KeyError(model_id)
    if reg["aliases"].get("champion") == model_id:
        raise ValueError(f"{model_id} is the champion")
    previous = reg["aliases"].get("challenger")
    reg["aliases"]["challenger"] = model_id
    reg["history"].append({"event": "challenger", "alias": "challenger", "model_id": model_id, "previous": previous,
                           "requested_by": requested_by.strip(), "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    save(reg)
    return reg


def record_gate(model_id: str, gate_report: dict) -> dict:
    """Attach a gate report to a registered model (its own entry only)."""
    reg = load()
    entry = next((m for m in reg["models"] if m["model_id"] == model_id), None)
    if entry is None:
        raise KeyError(model_id)
    kept = [a for a in (entry.get("gate") or {}).get("attestations", []) if a["check"] in gate_report.get("manual_checks_open", [])]
    entry["gate"] = gate_report | ({"attestations": kept} if kept else {})       # attestations survive a re-run of the gate
    reg["history"].append({"event": "gate", "model_id": model_id, "passed": bool(gate_report.get("passed")),
                           "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    save(reg)
    return entry


def open_manual_checks(entry: dict) -> list[str]:
    """Manual gate checks (``M1`` ...) of an entry that no named person has attested yet."""
    gate = entry.get("gate") or {}
    done = {a["check"] for a in gate.get("attestations", [])}
    return [c for c in gate.get("manual_checks_open", []) if c not in done]


def batch_only(entry: dict) -> bool:
    """True for a model the online scorer cannot serve yet. A label-history model counts as batch-only until
    its online path has been verified (``python -m finguard.challenger enable-online`` sets serving.online)."""
    serving = entry.get("serving") or {}
    if "online" in serving:
        return not serving["online"]
    return bool((entry.get("features") or {}).get("label_delay_days"))


def set_serving(model_id: str, online: bool, evidence: dict) -> dict:
    """Record whether the online scorer can serve a model, with the check that showed it."""
    reg = load()
    entry = next((m for m in reg["models"] if m["model_id"] == model_id), None)
    if entry is None:
        raise KeyError(model_id)
    entry["serving"] = {"online": bool(online), "batch": True, "evidence": evidence, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    reg["history"].append({"event": "serving", "model_id": model_id, "online": bool(online), "at": entry["serving"]["at"]})
    save(reg)
    return entry


def revoke(model_id: str, check: str, by: str, reason: str) -> dict:
    """Withdraw an attestation (e.g. one recorded with placeholder text). The attest and revoke events stay in the history."""
    if not by or not by.strip() or not reason or not reason.strip():
        raise ValueError("a revocation needs the person and the reason")
    reg = load()
    entry = next((m for m in reg["models"] if m["model_id"] == model_id), None)
    if entry is None:
        raise KeyError(model_id)
    gate = entry.get("gate") or {}
    before = gate.get("attestations", [])
    gate["attestations"] = [a for a in before if a["check"] != check]
    if len(gate["attestations"]) == len(before):
        raise ValueError(f"{model_id} has no attestation of {check}")
    entry["gate"] = gate
    reg["history"].append({"event": "revoke_attestation", "model_id": model_id, "check": check, "by": by.strip(),
                           "reason": reason.strip(), "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    save(reg)
    return entry


def attest(model_id: str, check: str, by: str, evidence: str) -> dict:
    """Record that a named person confirmed a manual gate check out of band (e.g. the operations team's
    confirmation of the label delay), with a reference to the evidence. Does not promote anything."""
    if not by or not by.strip() or not evidence or not evidence.strip():
        raise ValueError("an attestation needs the person (name and role) and a reference to the evidence")
    reg = load()
    entry = next((m for m in reg["models"] if m["model_id"] == model_id), None)
    if entry is None:
        raise KeyError(model_id)
    gate = entry.get("gate") or {}
    if check not in gate.get("manual_checks_open", []):
        raise ValueError(f"{check} is not an open manual check of {model_id} (open: {gate.get('manual_checks_open', [])}); "
                         "re-run the gate first if it lists checks by text")
    at = time.strftime("%Y-%m-%d %H:%M:%S")
    gate.setdefault("attestations", []).append({"check": check, "by": by.strip(), "evidence": evidence.strip(), "at": at})
    entry["gate"] = gate
    reg["history"].append({"event": "attest", "model_id": model_id, "check": check, "by": by.strip(), "at": at})
    save(reg)
    return entry


def promote(model_id: str, alias: str, approved_by: str) -> dict:
    if not approved_by or not approved_by.strip():
        raise ValueError("promotion needs the name of the person who approves it")
    reg = load()
    entry = next((m for m in reg["models"] if m["model_id"] == model_id), None)
    if entry is None:
        raise KeyError(model_id)
    if not (entry.get("gate") or {}).get("passed"):
        raise RuntimeError(f"{model_id} has no passing gate report; run `python -m finguard.gate` first")
    if alias == "champion" and open_manual_checks(entry):
        raise RuntimeError(f"{model_id} has open manual gate checks {open_manual_checks(entry)}; a named person must attest "
                           f"them first (python -m finguard.registry attest {model_id} --check ID --by NAME --evidence REF)")
    if alias == "champion" and batch_only(entry):
        raise RuntimeError(f"{model_id} is scored in batch only (label-history features); the API's online scorer cannot "
                           "serve it yet, so it cannot become the champion")
    previous = reg["aliases"].get(alias)
    reg["aliases"][alias] = model_id
    reg["history"].append({"event": "promote", "alias": alias, "model_id": model_id, "previous": previous,
                           "approved_by": approved_by.strip(), "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    if not (entry.get("mlflow") or {}).get("version") and not str((entry.get("mlflow") or {}).get("status", "")).startswith("not registered"):
        res = _mlflow_register(entry, config.ROOT / entry["model_file"])            # registered before MLflow was installed
        if res.get("version"):
            entry["mlflow"] = {k: res.get(k) for k in ("status", "name", "version", "run_id")}
    if (entry.get("mlflow") or {}).get("version"):
        _mlflow_alias(alias, entry["mlflow"]["version"], approved_by.strip(), model_id)
    save(reg)
    return reg


def rollback(alias: str, approved_by: str) -> dict:
    """Point ``alias`` back at the model it had before its last promotion (kept in the history)."""
    if not approved_by or not approved_by.strip():
        raise ValueError("a rollback needs the name of the person who approves it")
    reg = load()
    last = next((h for h in reversed(reg["history"]) if h.get("alias") == alias and h["event"] in ("promote", "rollback")), None)
    if last is None or last["event"] != "promote" or not last.get("previous"):
        raise RuntimeError(f"nothing to roll back for alias {alias}: its last change has no previous model")
    current, previous = reg["aliases"].get(alias), last["previous"]
    reg["aliases"][alias] = previous
    reg["history"].append({"event": "rollback", "alias": alias, "model_id": previous, "previous": current,
                           "approved_by": approved_by.strip(), "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    prev_entry = next((m for m in reg["models"] if m["model_id"] == previous), {})
    if (prev_entry.get("mlflow") or {}).get("version"):
        _mlflow_alias(alias, prev_entry["mlflow"]["version"], approved_by.strip(), previous)
    save(reg)
    return reg


def _environment() -> dict | None:
    """Python, library versions and LightGBM threads of the registering machine (new entries only;
    existing entries are never rewritten)."""
    try:
        from finguard import baseline
        return baseline.environment_summary()
    except Exception as exc:                       # the registry must not fail on a missing optional tool
        return {"error": f"{exc.__class__.__name__}: {exc}"}


def _mlflow_register(entry: dict, model_file: Path) -> dict:
    from finguard.mlops import tracking
    return tracking.register_model(entry, model_file)


def _mlflow_alias(alias: str, version, approved_by: str | None = None, model_id: str | None = None) -> None:
    from finguard.mlops import tracking
    res = tracking.set_alias(alias, str(version), approved_by, model_id)
    if not str(res.get("status", "")).startswith("alias"):
        print(f"MLflow alias not set: {res.get('status')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register"); r.add_argument("--name", default="lgbm_numeric")
    p = sub.add_parser("promote"); p.add_argument("model_id"); p.add_argument("--alias", default="champion"); p.add_argument("--approved-by", required=True)
    t = sub.add_parser("attest"); t.add_argument("model_id"); t.add_argument("--check", required=True)
    t.add_argument("--by", required=True); t.add_argument("--evidence", required=True)
    b = sub.add_parser("rollback"); b.add_argument("--alias", default="champion"); b.add_argument("--approved-by", required=True)
    v = sub.add_parser("revoke"); v.add_argument("model_id"); v.add_argument("--check", required=True)
    v.add_argument("--by", required=True); v.add_argument("--reason", required=True)
    sub.add_parser("show")
    a = ap.parse_args()
    if a.cmd == "register":
        print(json.dumps(register(a.name), indent=1, default=float)[:2000])
    elif a.cmd == "promote":
        print(json.dumps(promote(a.model_id, a.alias, a.approved_by)["aliases"], indent=1))
    elif a.cmd == "attest":
        e = attest(a.model_id, a.check, a.by, a.evidence)
        print(f"{a.check} attested for {a.model_id}; still open: {open_manual_checks(e) or 'none'}")
    elif a.cmd == "revoke":
        e = revoke(a.model_id, a.check, a.by, a.reason)
        print(f"{a.check} attestation withdrawn for {a.model_id}; open: {open_manual_checks(e) or 'none'}")
    elif a.cmd == "rollback":
        print(json.dumps(rollback(a.alias, a.approved_by)["aliases"], indent=1))
    else:
        reg = load()
        print(json.dumps({"aliases": reg["aliases"], "models": [{k: m[k] for k in ("model_id", "registered", "code")} | {
            "gate_passed": (m.get("gate") or {}).get("passed")} for m in reg["models"]], "history": reg["history"]}, indent=1))


if __name__ == "__main__":
    main()
