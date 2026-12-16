"""The challenger: package, register, serving check, shadow scoring and promotion gates. Never touches the champion.

    python -m finguard.challenger package label_history_30d          # bundle from the experiment run (validation only)
    python -m finguard.challenger register --requested-by "ROLE"     # registry entry + alias "challenger"
    python -m finguard.challenger verify                             # batch path == the experiment's saved test predictions
    python -m finguard.challenger enable-online                      # online path (the API's scorer) == them too -> serving.online
    python -m finguard.challenger shadow --transactions data/raw/test_transaction.csv --identity data/raw/test_identity.csv
    python -m finguard.challenger gate                               # promotion gates vs the champion -> report; promotes nothing

The challenger is ``label_history_30d`` (Phase B): the champion's 473 inputs plus four label-history
features (the proxy entity's confirmed-fraud history, labels at least 30 days old). Its package holds a
copy of the experiment's model file, a bundle with the champion's fitted feature builder and its own
isotonic calibrator and bands fitted on its validation-month scores, and a manifest with the run ID,
configuration, feature definition, metrics and caveats. Scoring it needs labels (``finguard.batch``:
ground truth of the labelled period, analyst decisions for later transactions), so the champion's online
MLflow wrapper does not serve it. The API's scorer computes the label history online too (from the entity's
earlier transactions and the case store); ``enable-online`` verifies that and records it in the registry.

Promotion is not done here. A passing gate report is a precondition; ``python -m finguard.registry
promote MODEL_ID --alias champion --approved-by NAME`` is the separate, explicit step.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from finguard import config
from finguard import experiments as X
from finguard import registry
from finguard.models import bundle as B
from finguard.models import dataset

CH_ROOT = Path(config.ROOT / "artifacts" / "challengers")
REPORT_ROOT = Path(config.REPORTS_DIR / "challenger")
DEFAULT = "label_history_30d"
REGISTRY_NAME = {"label_history_30d": "lgbm_label_history_30d", "label_history_60d": "lgbm_label_history_60d"}
DELAY = {"label_history_30d": 30, "label_history_60d": 60}
CAVEATS = [
    "The gain rests on confirmed fraud reaching the system within 30 days of a transaction (chargebacks, analyst "
    "confirmation). With a 60-day delay the measured test gain halves (+0.032 instead of +0.067 PR-AUC).",
    "Most of the gain is on entities with labelled history; on an entity's first-ever transaction it is +0.013 "
    "[+0.001, +0.026]. The model relies more on entity history than the champion does.",
    "Scoring needs labels: a transaction counts as fraud for these features only once fraud is confirmed "
    "(ground truth, or an analyst's confirmed_fraud decision for later transactions); everything else at least "
    "30 days old counts as not fraud, as in training.",
    "Without label feedback after the labelled period (day 181), the features only know fraud confirmed by then: "
    "on the later file (days 212-394) they go stale, so the test-month gain cannot be assumed there. The shadow "
    "run compares scores only; it cannot measure performance.",
]

# Gate thresholds (set before the gate was run; see README "Challenger").
GATES = {"serving_max_abs_raw_difference": 1e-9, "min_valid_gain": X.RULE["min_valid_gain"],
         "max_valid_never_seen_loss": X.RULE["max_valid_never_seen_loss"], "min_test_diff_lo": 0.0,
         "group_min_frauds": 100, "group_max_harm": 0.0, "max_test_ece": 0.01, "max_brier_increase": 0.0,
         "high_share_range": (0.005, 0.02), "shadow_high_share_range": (0.0025, 0.04)}


def package_dir(name: str = DEFAULT) -> Path:
    return CH_ROOT / name


def _manifest(name: str = DEFAULT) -> dict:
    return json.loads((package_dir(name) / "manifest.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- package
def package(name: str = DEFAULT, run_id: str | None = None, replace: bool = False) -> dict:
    """Build the challenger package from an experiment run: model copy, bundle (validation-only
    calibration and bands), manifest. An existing package is never overwritten without ``replace``."""
    if name not in X.EXPERIMENTS:
        raise KeyError(name)
    if name not in DELAY:
        raise ValueError(f"{name} is not a label-history experiment")
    run = X.EXP_DIR / run_id if run_id else X.latest_run(name)
    if run is None or not (run / "model.txt").exists():
        raise FileNotFoundError(f"no finished run of {name}: python -m finguard.experiments run {name}")
    out = package_dir(name)
    if out.exists() and not replace:
        raise FileExistsError(f"{out} exists; pass --replace to rebuild it from {run.name}")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    info = json.loads((run / "info.json").read_text(encoding="utf-8"))
    cols = json.loads((run / "columns.json").read_text(encoding="utf-8"))["columns"]
    with np.load(run / "preds.npz") as z:
        preds = {k: z[k] for k in z.files}
    codes = cfg.get("codes_as", "numeric")
    fs = dataset.load("main", codes)
    if not np.array_equal(preds["valid_idx"], np.flatnonzero(fs.masks["valid"])):
        raise AssertionError("the run's validation predictions do not line up with the validation month")
    with open(Path(config.ROOT / "artifacts" / "phase2" / "model_bundle.pkl"), "rb") as f:
        champ = pickle.load(f)
    same, detail = B.same_builder(champ["builder"], fs.builder)
    if not same:
        raise AssertionError(f"the feature cache's builder differs from the serving bundle's: {detail}")
    b = B.build(fs.builder, fs.y[preds["valid_idx"]], preds, codes, {"columns": cols})     # validation labels only
    b["model_file"] = f"artifacts/challengers/{name}/model.txt"
    b["label_history"] = {"delay_days": DELAY[name], "features": [c for c in cols if c.startswith("lab_")]}
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    shutil.copyfile(run / "model.txt", tmp / "model.txt")
    (tmp / "columns.json").write_text(json.dumps({"columns": cols}), encoding="utf-8")
    with open(tmp / "bundle.pkl", "wb") as f:
        pickle.dump(b, f, protocol=pickle.HIGHEST_PROTOCOL)
    ev = json.loads((run / "evaluation.json").read_text(encoding="utf-8")) if (run / "evaluation.json").exists() else None
    from finguard import fingerprint as FP
    man = {"name": name, "registry_name": REGISTRY_NAME[name], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "experiment_run": run.name, "experiment": cfg["experiment"], "config_sha256": FP.digest(cfg["experiment"]),
           "params": {**cfg["base_params"], **cfg.get("params_override", {})}, "best_iteration": info["best_iteration"],
           "features": {"n": len(cols), "columns_sha256": FP.digest(cols), "added": b["label_history"]["features"],
                        "label_delay_days": DELAY[name], "definition": "finguard.experiments.label_history",
                        "label_policy": CAVEATS[2]},
           "dataset": {"interim_manifest_sha256": registry._sha(config.INTERIM_DIR / "manifest.json"),
                       "raw_md5": config.RAW_MD5, "split_days": config.SPLIT_DAYS},
           "code": registry.code_fingerprint(),
           "calibration": {"fitted_on": "validation month only", "thresholds_raw": {"high": b["bands"].high, "medium": b["bands"].medium}},
           "metrics": {"valid": info["valid"], "test": info["test"]}, "evaluation_file": f"{run.name}/evaluation.json" if ev else None,
           "outputs": {f: FP.sha256(tmp / f) for f in ("model.txt", "bundle.pkl", "columns.json")},
           "source_model_sha256": FP.sha256(run / "model.txt"), "caveats": CAVEATS}
    (tmp / "manifest.json").write_text(json.dumps(man, indent=1, default=float), encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    tmp.replace(out)
    return man


def load_scorer(name: str = DEFAULT) -> SimpleNamespace:
    """A scorer with the champion Scorer's attributes, for ``finguard.batch.score_frame``."""
    import lightgbm as lgb
    d = package_dir(name)
    with open(d / "bundle.pkl", "rb") as f:
        b = pickle.load(f)
    man = _manifest(name)
    reg = registry.load()
    entry = next((m for m in reg["models"] if m.get("model_sha256") == man["outputs"]["model.txt"]), None)
    path = Path(config.ROOT / b["model_file"])
    return SimpleNamespace(builder=b["builder"], columns=b["columns"]["columns"], booster=lgb.Booster(model_file=str(path)),
                           iso=b["isotonic"], bands=b["bands"], label_delay_days=b["label_history"]["delay_days"],
                           model_path=path, bundle_path=d / "bundle.pkl",
                           model_version=entry["model_id"] if entry else f"{REGISTRY_NAME[name]}@{man['outputs']['model.txt'][:12]}")


# --------------------------------------------------------------------------- register
def register(name: str = DEFAULT, requested_by: str = "") -> dict:
    entry = registry.register_package(package_dir(name), REGISTRY_NAME[name])
    registry.set_challenger(entry["model_id"], requested_by)
    return entry


def _entry(name: str = DEFAULT) -> dict:
    man = _manifest(name)
    reg = registry.load()
    entry = next((m for m in reg["models"] if m.get("model_sha256") == man["outputs"]["model.txt"]), None)
    if entry is None:
        raise KeyError(f"{name} is not registered: python -m finguard.challenger register --requested-by ROLE")
    return entry


# --------------------------------------------------------------------------- serving check (labelled test month)
def verify(name: str = DEFAULT) -> dict:
    """The test month through the batch path (history = days 0-151 with their labels), compared with
    the experiment's saved test predictions: equal raw scores mean the served features, including the
    label history, are the features the model was trained and evaluated on."""
    from finguard import batch
    from finguard.data.ingest import load_table
    man = _manifest(name)
    table = load_table("train")
    lo, _ = config.SPLIT_DAYS["test"]
    test = table["day"].between(*config.SPLIT_DAYS["test"]).to_numpy()
    hist = table.loc[~test & (table["day"] < lo)].reset_index(drop=True)
    bt = table.loc[test].drop(columns=[config.TARGET]).reset_index(drop=True)
    h = hist[batch.HISTORY_COLUMNS].copy()
    h[batch.LABEL] = hist[config.TARGET].astype("Int8")
    sc = load_scorer(name)
    res = batch.score_frame(sc, bt, h, explain=False)
    with np.load(X.EXP_DIR / man["experiment_run"] / "preds.npz") as z:
        saved, idx = z["test_raw"], z["test_idx"]
    if not np.array_equal(table[config.KEY].to_numpy()[idx], res[config.KEY].to_numpy()):
        raise AssertionError("row order differs from the saved predictions")
    diff = np.abs(res["raw_score"].to_numpy() - saved)
    return {"rows": int(len(res)), "max_abs_raw_difference": float(diff.max()), "labels_used": sc.labels_used,
            "bands": res["band"].value_counts().to_dict(), "high_share": float((res["band"] == "High").mean())}


# --------------------------------------------------------------------------- online path (one transaction at a time)
def verify_online(name: str = DEFAULT, n: int = 500, seed: int = 0) -> dict:
    """``n`` test-month transactions scored one at a time through the scorer the API uses
    (``Scorer.score_transaction`` with the entity's earlier labelled transactions from the entity store),
    compared with the experiment's saved test predictions. Equal raw scores mean the online path builds
    the training features, label history included."""
    from finguard.serving.entity_store import EntityStore
    from finguard.serving.scorer import Scorer
    man = _manifest(name)
    sc = Scorer(bundle_path=package_dir(name) / "bundle.pkl")
    store = EntityStore.from_interim()
    with np.load(X.EXP_DIR / man["experiment_run"] / "preds.npz") as z:
        idx, saved = z["test_idx"], z["test_raw"]
    pick = np.sort(np.random.RandomState(seed).choice(len(idx), min(n, len(idx)), replace=False))
    captured: dict = {}
    orig = sc.score_features

    def capture(feats):
        out = orig(feats)
        captured["raw"] = float(out["raw_score"].iloc[0])
        return out
    sc.score_features = capture
    diffs, t0 = [], time.time()
    for i in pick:
        row = store.table.iloc[[int(idx[i])]]
        sc.score_transaction(row, store.history(row), explain=False)
        diffs.append(abs(captured["raw"] - float(saved[i])))
    return {"rows": int(len(pick)), "max_abs_raw_difference": float(max(diffs)), "seed": seed,
            "ms_per_transaction": round(1000 * (time.time() - t0) / len(pick), 1), "labels_used_last": sc.labels_used}


def enable_online(name: str = DEFAULT, n: int = 500) -> dict:
    """Mark the challenger servable online once its online path reproduces the training features (G10)."""
    v = verify_online(name, n)
    ok = v["max_abs_raw_difference"] <= GATES["serving_max_abs_raw_difference"]
    registry.set_serving(_entry(name)["model_id"], ok, {"check": "G10 online path = training features", **v})
    return {"online": ok, **v}


# --------------------------------------------------------------------------- shadow scoring (unlabelled batch)
def shadow(transactions: Path, identity: Path | None, name: str = DEFAULT, chunk: int = 100_000) -> dict:
    """Champion and challenger on the same batch, same history, no history update, no labels of the batch.
    Writes both scores per transaction and a comparison; describes scores only, not performance."""
    from scipy.stats import spearmanr
    from finguard import batch
    from finguard import fingerprint as FP
    store = batch.HistoryStore()
    man = store.manifest
    bt, report = batch.read_batch(transactions, identity, man["time_origin_seconds"])
    hist = store.load()
    dup = np.intersect1d(bt[config.KEY].to_numpy(), hist[config.KEY].to_numpy())
    if len(dup):
        raise ValueError(f"{len(dup)} TransactionID(s) already in the history; shadow-score a batch before it is appended")
    champ, chal = batch.load_scorer("champion"), load_scorer(name)
    t0 = time.time()
    a = batch.score_frame(champ, bt, hist, chunk=chunk, explain=False)
    t_champ = time.time() - t0
    t0 = time.time()
    b = batch.score_frame(chal, bt, hist, chunk=chunk, explain=False, feedback=batch.feedback_labels())
    t_chal = time.time() - t0
    run_id = FP.new_run_id(f"shadow-{name}")
    d = REPORT_ROOT / name / run_id
    d.mkdir(parents=True, exist_ok=False)
    both = pd.DataFrame({config.KEY: a[config.KEY], "day": a["day"], "champion_probability": a["probability"],
                         "champion_band": a["band"], "challenger_probability": b["probability"], "challenger_band": b["band"]})
    both.to_csv(d / "scores.csv.gz", index=False, compression="gzip")
    order = ["High", "Medium", "Low"]
    agree = pd.crosstab(both["champion_band"], both["challenger_band"]).reindex(index=order, columns=order, fill_value=0)
    hi_a, hi_b = set(both.loc[both["champion_band"] == "High", config.KEY]), set(both.loc[both["challenger_band"] == "High", config.KEY])
    summary = {"run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "input": report, "rows": int(len(both)),
               "days": [int(both["day"].min()), int(both["day"].max())],
               "champion": {"model_version": champ.model_version, "band_share": a["band"].value_counts(normalize=True).reindex(order).fillna(0).to_dict(),
                            "mean_probability": float(a["probability"].mean()), "seconds": round(t_champ, 1)},
               "challenger": {"model_version": chal.model_version, "band_share": b["band"].value_counts(normalize=True).reindex(order).fillna(0).to_dict(),
                              "mean_probability": float(b["probability"].mean()), "seconds": round(t_chal, 1), "labels_used": chal.labels_used},
               "spearman_probability": float(spearmanr(a["raw_score"], b["raw_score"]).statistic),
               "band_agreement": {"rows": agree.to_dict(), "share_same_band": float(np.trace(agree.to_numpy()) / len(both))},
               "high_overlap_jaccard": len(hi_a & hi_b) / max(len(hi_a | hi_b), 1),
               "note": "unlabelled batch: these compare the two models' scores, not their fraud-detection performance"}
    (d / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary


def latest_shadow(name: str = DEFAULT) -> dict | None:
    d = REPORT_ROOT / name
    runs = sorted(d.glob("shadow-*/summary.json"), key=lambda p: p.stat().st_mtime_ns) if d.exists() else []
    return json.loads(runs[-1].read_text(encoding="utf-8")) if runs else None


# --------------------------------------------------------------------------- promotion gates
def gate(name: str = DEFAULT, verify_result: dict | None = None) -> dict:
    """Every gate of the challenger against the champion. Writes the report and attaches it to the
    challenger's registry entry. Promotes nothing; the champion's files and alias are not touched."""
    entry = _entry(name)
    man = _manifest(name)
    reg = registry.load()
    champion_id = reg["aliases"].get("champion")
    sel = json.loads((X.REPORT_DIR / "selection.json").read_text(encoding="utf-8"))
    rows = {r["experiment"]: r for r in sel["table"]}
    ev = json.loads((X.EXP_DIR / man["experiment_run"] / "evaluation.json").read_text(encoding="utf-8"))
    base_ev = json.loads((X.REPORT_DIR / "improvement.json").read_text(encoding="utf-8"))["evaluations"][X.BASELINE]
    g = GATES
    checks = []

    def check(gid: str, what: str, ok: bool | None, detail: str) -> None:
        checks.append({"gate": gid, "check": what, "passed": ok, "detail": detail})

    from finguard import fingerprint as FP
    check("G1", "package integrity: files match the manifest and the registry",
          all(FP.sha256(package_dir(name) / f) == h for f, h in man["outputs"].items()) and entry["model_sha256"] == man["outputs"]["model.txt"],
          f"{entry['model_id']}; model {entry['model_sha256'][:12]}")
    v = verify_result or verify(name)
    check("G2", "served features = trained features (test month through the batch path)",
          v["max_abs_raw_difference"] <= g["serving_max_abs_raw_difference"],
          f"max |raw difference| {v['max_abs_raw_difference']:.3g} over {v['rows']:,} rows")
    r = rows[name]
    check("G3", "selection rule on the validation month", bool(r["qualifies"]),
          f"PR-AUC {r['valid_pr_auc']:.4f} ({r['valid_gain']:+.4f}); never seen in training {r['valid_pr_auc_never_seen']:.4f} "
          f"({r['valid_never_seen_change']:+.4f})")
    d = ev["test_minus_baseline_pr_auc"]
    check("G4", "test PR-AUC better than the champion (paired, entity blocks)", d["all test rows"]["lo"] > g["min_test_diff_lo"],
          f"{d['all test rows']['difference']:+.4f} [{d['all test rows']['lo']:+.4f}, {d['all test rows']['hi']:+.4f}]")
    frauds = {gr["label"]: gr["frauds"] for gr in ev["test_groups"]["entity_status"] + ev["test_groups"]["identity"]}
    harmed = [k for k, x in d.items() if k != "all test rows" and frauds.get(k, 0) >= g["group_min_frauds"] and x["hi"] < g["group_max_harm"]]
    check("G5", f"no group with >= {g['group_min_frauds']} frauds significantly worse (entity status, identity)", not harmed,
          "worse: " + ", ".join(harmed) if harmed else f"{sum(1 for k in d if k != 'all test rows' and frauds.get(k, 0) >= g['group_min_frauds'])} groups checked")
    t, bt = ev["test"], base_ev["test"]
    check("G6", "calibration on the test month (isotonic fitted on validation)",
          t["ece_calibrated"] <= g["max_test_ece"] and t["brier_calibrated"] <= bt["brier_calibrated"] + g["max_brier_increase"],
          f"ECE {t['ece_calibrated']:.4f} (champion {bt['ece_calibrated']:.4f}); Brier {t['brier_calibrated']:.4f} (champion {bt['brier_calibrated']:.4f})")
    lo, hi = g["high_share_range"]
    check("G7", "High band share on the test month within the planned range", lo <= v["high_share"] <= hi,
          f"{v['high_share']:.2%} (planned 1%, allowed {lo:.1%}-{hi:.1%})")
    lat_c, lat_b = r.get("latency_ms_per_10k_rows"), rows[X.BASELINE].get("latency_ms_per_10k_rows")
    check("G8", "model latency not above the champion's (prediction only)", lat_c is not None and lat_b is not None and lat_c <= lat_b,
          f"{lat_c:.0f} vs {lat_b:.0f} ms per 10,000 rows" if lat_c and lat_b else "not measured")
    sh = latest_shadow(name)
    if sh is None:
        check("G9", "shadow scoring of an unlabelled batch", False, "no shadow run: python -m finguard.challenger shadow ...")
    else:
        share = sh["challenger"]["band_share"]["High"]
        lo, hi = g["shadow_high_share_range"]
        check("G9", "shadow run: challenger High share in a sane range on the unlabelled batch", lo <= share <= hi,
              f"{share:.2%} vs champion {sh['champion']['band_share']['High']:.2%} on {sh['rows']:,} rows "
              f"(days {sh['days'][0]}-{sh['days'][1]}); Spearman {sh['spearman_probability']:.3f}; "
              f"same band {sh['band_agreement']['share_same_band']:.1%}")
    serving = entry.get("serving") or {}
    ev10 = serving.get("evidence") or {}
    check("G10", "online path (one transaction at a time, the API's scorer) = training features",
          bool(serving.get("online")) and ev10.get("max_abs_raw_difference", 1) <= g["serving_max_abs_raw_difference"],
          f"max |raw difference| {ev10['max_abs_raw_difference']:.3g} over {ev10['rows']} transactions, "
          f"{ev10['ms_per_transaction']} ms each" if ev10 else "not verified: python -m finguard.challenger enable-online")
    check("M1", "the 30-day label delay holds in operations (manual: chargeback and confirmation lead times)", None,
          "not checkable from the data; needs the operations team's confirmation")
    automated = [c for c in checks if c["passed"] is not None]
    report = {"challenger": entry["model_id"], "champion": champion_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
              "thresholds": {k: list(v) if isinstance(v, tuple) else v for k, v in g.items()}, "checks": checks,
              "passed": all(c["passed"] for c in automated),
              "manual_checks_open": [c["gate"] for c in checks if c["passed"] is None],
              "manual_checks": {c["gate"]: c["check"] for c in checks if c["passed"] is None},
              "decision": ("automated gates passed; promotion still needs the manual check attested by a named person "
                           "(python -m finguard.registry attest ...) and a named approver") if all(c["passed"] for c in automated)
                          else "automated gates failed: stays challenger",
              "caveats": CAVEATS, "champion_untouched": True}
    out = REPORT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    registry.record_gate(entry["model_id"], {k: report[k] for k in ("passed", "created", "manual_checks_open", "manual_checks", "decision")}
                         | {"report": f"reports/challenger/{name}/gate_report.json"})
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("package")
    p.add_argument("name", nargs="?", default=DEFAULT, choices=list(DELAY))
    p.add_argument("--run-id", default=None)
    p.add_argument("--replace", action="store_true")
    r = sub.add_parser("register")
    r.add_argument("--name", default=DEFAULT, choices=list(DELAY))
    r.add_argument("--requested-by", required=True)
    sub.add_parser("verify")
    o = sub.add_parser("enable-online")
    o.add_argument("--n", type=int, default=500)
    s = sub.add_parser("shadow")
    s.add_argument("--transactions", type=Path, required=True)
    s.add_argument("--identity", type=Path, default=None)
    sub.add_parser("gate")
    sub.add_parser("show")
    a = ap.parse_args()
    if a.cmd == "package":
        m = package(a.name, a.run_id, a.replace)
        print(f"packaged {a.name} from {m['experiment_run']} -> {package_dir(a.name)}")
    elif a.cmd == "register":
        e = register(a.name, a.requested_by)
        print(f"registered {e['model_id']}; alias challenger -> {e['model_id']}; champion: {registry.load()['aliases'].get('champion')}")
    elif a.cmd == "verify":
        v = verify()
        print(json.dumps(v, indent=1, default=str))
        raise SystemExit(0 if v["max_abs_raw_difference"] <= GATES["serving_max_abs_raw_difference"] else 1)
    elif a.cmd == "enable-online":
        r = enable_online(n=a.n)
        print(json.dumps(r, indent=1, default=str))
        raise SystemExit(0 if r["online"] else 1)
    elif a.cmd == "shadow":
        print(json.dumps(shadow(a.transactions, a.identity), indent=1, default=str))
    elif a.cmd == "gate":
        rep = gate()
        for c in rep["checks"]:
            mark = "PASS" if c["passed"] else ("open" if c["passed"] is None else "FAIL")
            print(f"{c['gate']:3s} {mark:4s} {c['check']}: {c['detail']}")
        print(rep["decision"])
    else:
        reg = registry.load()
        print(json.dumps({"aliases": reg["aliases"], "challenger": next((m for m in reg["models"]
              if m["model_id"] == reg["aliases"].get("challenger")), None)}, indent=1, default=str))


if __name__ == "__main__":
    main()
