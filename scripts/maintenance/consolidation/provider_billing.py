#!/usr/bin/env python3
"""What the PROVIDER billed, set beside what the run records booked.

    # fetch a snapshot (read-only provider calls, $0) and commit it as evidence, in the budget/provider/ of the
    # experiment that fetches it (`shared.budget_records`; an account-wide snapshot is kept once, there)
    PYTHONPATH=src python scripts/maintenance/consolidation/provider_billing.py \
        fetch --start 2026-06-01 --out logs/stages/stage-<n>/<experiment>/budget/provider/runpod_billing_<date>.json
    # compare a committed snapshot with the records
    PYTHONPATH=src python scripts/maintenance/consolidation/provider_billing.py \
        report --snapshot logs/stages/stage-<n>/<experiment>/budget/provider/runpod_billing_<date>.json

Every balance in this repository is derived from run records
(`derive_budget.py`), which is right for what each book is PERMITTED to spend
and blind to anything the records do not hold. The provider's own billing
history is the independent check: each billed pod is attributed to the run
record that names it, and what no record names is reported as unattributed --
never assumed to belong to the project, and never assumed not to.

REST API v2 (`/v2/billing/pods`, `/v2/billing/network-volumes`; v1 retires
2026-11-15). v2 answers ``{"records": [...], "metadata": {..., "totals"}}`` with
``totalAmount`` and an RFC 3339 bucket; `fetch` keeps every v2 field and adds the
names this repository's readers use (``amount``, a pod row's ``time``, a volume
row's ``startDate``). Two differences from v1 are real, not renames: v2's pod
records include CPU pods (v1 left them out), and a network-volume record is ONE
VOLUME's day with its ``networkVolumeId`` (v1 summed every volume into one row
without an id and billed more hours than a volume existed). A snapshot of either
version reads the same way; ``query.api`` says which.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REST = "https://api.runpod.io/v2"
SCHEMA = "aadistill.provider_billing_snapshot/v1"


def _day(t: str) -> str:
    """``2026-07-22T00:00:00Z`` -> ``2026-07-22 00:00:00``: v1's bucket spelling, which readers slice."""
    return str(t).replace("T", " ").rstrip("Z")


def v2_rows(body: dict, kind: str) -> list[dict]:
    """A v2 billing answer's records with the v1 names beside v2's own: ``amount`` is ``totalAmount``; a pod row's
    ``time`` and a volume row's ``startDate`` are the bucket's start. Refuses an answer that is not v2's shape."""
    if not isinstance(body, dict) or not isinstance(body.get("records"), list):
        raise ValueError(f"the {kind} billing answer has no records list: {str(body)[:200]}")
    out = []
    for r in body["records"]:
        row = {**r, "amount": float(r["totalAmount"])}
        row["time" if kind == "pods" else "startDate"] = _day(r["startTime"])
        out.append(row)
    total = float(((body.get("metadata") or {}).get("totals") or {}).get("totalAmount", 0.0))
    if abs(sum(x["amount"] for x in out) - total) > 1e-6:
        raise ValueError(f"the {kind} billing records sum to {sum(x['amount'] for x in out)}, the totals to {total}")
    return out


def fetch(api_key: str, start: str, end: str) -> dict:
    """Day-bucketed pod and network-volume billing, plus the account's live
    state. Read-only. A non-browser User-Agent is required: the default Python
    one is refused by the provider's edge (HTTP 403, error 1010)."""
    def get(path: str):
        req = urllib.request.Request(
            REST + path, headers={"Authorization": f"Bearer {api_key}",
                                  "User-Agent": "curl/8.0",
                                  "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode())

    #: v2 buckets are half-open [startTime, endTime): the end is the day after `end`
    stop = (datetime.fromisoformat(end) + timedelta(days=1)).strftime("%Y-%m-%d")
    window = f"bucketSize=day&startTime={start}T00:00:00Z&endTime={stop}T00:00:00Z"
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from aadistill.infrastructure.provider import RunPodProvider
    prov = RunPodProvider(api_key)
    bal, res = prov.account_balance(), prov.account_resources()
    return {
        "schema": SCHEMA,
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": {"endpoint": REST, "api": "rest_v2", "window": window},
        #: the balance's and the resource listing's own `known` and `error` side
        #: by side: merging them let an unreadable listing read as known
        "account": {**bal.as_dict(), "pods": list(res.pods),
                    "network_volumes": list(res.network_volumes),
                    "known": bool(bal.known and res.known),
                    "balance_known": bal.known, "balance_error": bal.error,
                    "resources_known": res.known, "resources_error": res.error,
                    "error": "; ".join(e for e in (bal.error, res.error) if e) or None},
        "pods": v2_rows(get(f"/billing/pods?{window}"), "pods"),
        "networkvolumes": v2_rows(get(f"/billing/network-volumes?{window}"), "networkvolumes"),
    }


def run_records(root: Path) -> dict[str, list[dict]]:
    """pod id -> the runs that CREATED it: a session record or closeout whose own
    `pod_id`, or one of whose draws, is that pod."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    logs = root / "logs"
    for path in sorted([*logs.rglob("runtime/session.json"),
                        *logs.rglob("closeout/outcome.json")]):
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        pods = {doc.get("pod_id")} | {d.get("pod_id") for d in doc.get("draws") or []
                                     if isinstance(d, dict)}
        run_dir = path.parent.parent
        for pid in pods - {None, ""}:
            out[pid][run_dir.as_posix()] = {
                "run_dir": run_dir.relative_to(root).as_posix(),
                "run_id": doc.get("run_id") or run_dir.name}
    return {pid: list(runs.values()) for pid, runs in out.items()}


#: Files that list billed pods BECAUSE they are the billing evidence: the
#: snapshots themselves and every reconciliation written from them. A pod they
#: name is not thereby known to the repository -- committing the list of
#: unattributed pods once made all 53 of them read as "mentioned".
#: Since 2026-12-02 the snapshots and audits live in each experiment's ``budget/`` (`shared.budget_records`), so the
#: exclusions are globs over every owner (before, the one ``logs/budget/{provider,audits}/``).
BILLING_EVIDENCE = (":(exclude,glob)**/budget/provider/**",
                    ":(exclude,glob)**/budget/audits/**",
                    ":(exclude)**/budget_reconciliation.json",
                    ":(exclude)**/provider_attribution.json")

#: A file that cites a billing snapshot was written FROM the billing evidence --
#: every reconciliation records the snapshot it read (`snapshot_identity`) --
#: so whatever pods it lists, it attributes none of them. This is what keeps a
#: NEW reconciliation, wherever it is committed, from changing attribution: the
#: path list above only knows the reports that existed when it was written (the
#: H1 budget position, committed after it, made all 53 pods read as mentioned).
#: ``budget/provider/`` matches a snapshot path before the 2026-12-02 move (``logs/budget/provider/...``) and after it
#: (``logs/stages/.../budget/provider/...``). The decision records split out of the old ``logs/budget/decisions.md``
#: carry its source marker: that file cited snapshots, so each of its pieces stays what the whole file was -- billing-
#: derived -- and a pod named only there stays unattributed, exactly as before the split.
SNAPSHOT_CITATIONS = ("budget/provider/", SCHEMA, "<!-- logs/budget/decisions.md lines ")


def _git_grep(root: Path, *args: str) -> list[str]:
    import subprocess
    out = subprocess.run(["git", "grep", *args], cwd=root, capture_output=True, text=True)
    return [line for line in out.stdout.splitlines() if line]


def mentioned(root: Path, ids: list[str]) -> set[str]:
    """Which ids appear in a tracked file that is not billing evidence and does
    not cite a billing snapshot. A pod a record mentions without having created
    it (a hand-written ledger line, an older layout) is at least not unknown to
    the repository; a pod only the billing evidence or a report derived from it
    names stays unattributed."""
    if not ids:
        return set()
    pattern = sum((["-e", i] for i in ids), [])
    files = _git_grep(root, "-l", "-F", *pattern, "--", ".", *BILLING_EVIDENCE)
    if not files:
        return set()
    literal = [f":(literal){f}" for f in files]
    derived = set(_git_grep(root, "-l", "-F",
                            *sum((["-e", c] for c in SNAPSHOT_CITATIONS), []), "--", *literal))
    keep = [f":(literal){f}" for f in files if f not in derived]
    return set(_git_grep(root, "-h", "-o", "-F", *pattern, "--", *keep)) if keep else set()


def billed_by_pod(snapshot: dict) -> dict[str, dict]:
    pods: dict[str, dict] = {}
    for row in snapshot["pods"]:
        rec = pods.setdefault(row["podId"], {"usd": 0.0, "days": []})
        rec["usd"] += float(row["amount"])
        rec["days"].append(row["time"][:10])
    return pods


def volumes_by_day(snapshot: dict) -> dict[str, float]:
    """Billed storage per UTC day; a v2 snapshot has one row per volume per day, summed here."""
    days: dict[str, float] = defaultdict(float)
    for row in snapshot["networkvolumes"]:
        days[row["startDate"][:10]] += float(row["amount"])
    return dict(days)


def compare_v1_v2(raw: dict) -> dict:
    """Item by item, one window read from both APIs (``raw``: ``{"fetched_utc", "v1": {"pods", "networkvolumes"},
    "v2": {"pods", "network_volumes"}}``, the answers as received): every pod's v1 and v2 totals and their difference,
    the pods only one of them bills, and per UTC day v1's single volume row against v2's per-volume rows summed."""
    v1p, v1v = raw["v1"]["pods"], raw["v1"]["networkvolumes"]
    v2p, v2v = raw["v2"]["pods"]["records"], raw["v2"]["network_volumes"]["records"]
    pods: dict[str, dict] = defaultdict(lambda: {"v1": 0.0, "v2": 0.0, "v2_cpu": 0.0})
    for r in v1p:
        pods[r["podId"]]["v1"] += float(r["amount"])
    for r in v2p:
        pods[r["podId"]]["v2"] += float(r["totalAmount"])
        pods[r["podId"]]["v2_cpu"] += float(r.get("cpuAmount") or 0.0)
    rows = {pid: {k: round(v, 6) for k, v in d.items()} | {"diff": round(d["v2"] - d["v1"], 6)} for pid, d in pods.items()}
    days: dict[str, dict] = defaultdict(lambda: {"v1": 0.0, "v2": 0.0, "v2_by_volume": {}})
    for r in v1v:
        days[r["startDate"][:10]]["v1"] += float(r["amount"])
    for r in v2v:
        d = days[str(r["startTime"])[:10]]
        d["v2"] += float(r["totalAmount"])
        d["v2_by_volume"][r["networkVolumeId"]] = round(float(r["totalAmount"]), 6)
    vol = {k: {"v1": round(v["v1"], 6), "v2": round(v["v2"], 6), "diff": round(v["v2"] - v["v1"], 6),
               "v2_by_volume": v["v2_by_volume"]} for k, v in sorted(days.items())}
    t1 = sum(r["v1"] for r in rows.values()) + sum(v["v1"] for v in vol.values())
    t2 = sum(r["v2"] for r in rows.values()) + sum(v["v2"] for v in vol.values())
    return {"fetched_utc": raw.get("fetched_utc"), "windows": {"v1": raw["v1"].get("window"), "v2": raw["v2"].get("window")},
            "totals": {"pods": {"v1": round(sum(r["v1"] for r in rows.values()), 4), "v2": round(sum(r["v2"] for r in rows.values()), 4)},
                       "network_volumes": {"v1": round(sum(v["v1"] for v in vol.values()), 4),
                                           "v2": round(sum(v["v2"] for v in vol.values()), 4)},
                       "all": {"v1": round(t1, 4), "v2": round(t2, 4), "diff": round(t2 - t1, 4)}},
            "pods_only_in_v2": {k: v for k, v in rows.items() if v["v1"] == 0 and v["v2"] > 0},
            "pods_only_in_v1": {k: v for k, v in rows.items() if v["v2"] == 0 and v["v1"] > 0},
            "pods_that_differ": {k: v for k, v in rows.items() if v["v1"] and v["v2"] and abs(v["diff"]) > 1e-6},
            "pods_equal": sum(1 for v in rows.values() if v["v1"] and v["v2"] and abs(v["diff"]) <= 1e-6),
            "volume_days": vol}


def snapshot_identity(path: Path, root: Path) -> dict:
    return {"path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def report(root: Path, snapshot_path: Path) -> dict:
    """Project-wide: provider total against the derived project cumulative,
    and every billed pod no record names."""
    snap = json.loads(snapshot_path.read_text())
    pods = billed_by_pod(snap)
    created = run_records(root)
    loose = [p for p in pods if p not in created]
    named = mentioned(root, loose)
    unattributed = sorted(
        ({"pod_id": p, "usd": round(pods[p]["usd"], 4), "first_day": min(pods[p]["days"])}
         for p in loose if p not in named), key=lambda r: (r["first_day"], r["pod_id"]))
    by_month: dict[str, float] = defaultdict(float)
    for r in unattributed:
        by_month[r["first_day"][:7]] += r["usd"]
    sys.path.insert(0, str(root / "scripts"))
    from maintenance.consolidation.derive_budget import derive
    project = derive(root)["project"]
    pod_total = round(sum(p["usd"] for p in pods.values()), 4)
    vol_total = round(sum(volumes_by_day(snap).values()), 4)
    return {
        "snapshot": snapshot_identity(snapshot_path, root),
        "provider_billed_usd": {"pods": pod_total, "network_volumes": vol_total,
                                "total": round(pod_total + vol_total, 4)},
        "records_cumulative_usd": project.get("cumulative_spend_usd"),
        "provider_minus_records_usd": round(
            pod_total + vol_total - float(project.get("cumulative_spend_usd") or 0), 4),
        "pods_billed": len(pods),
        "pods_created_by_a_run_record": sum(1 for p in pods if p in created),
        "pods_only_mentioned": sorted(p for p in loose if p in named),
        "pods_unattributed": unattributed,
        "unattributed_usd_by_first_month": {k: round(v, 4)
                                            for k, v in sorted(by_month.items())},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--start", required=True)
    f.add_argument("--end", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    f.add_argument("--out", required=True)
    f.add_argument("--runpod-config", default="~/.runpod/config.toml")
    r = sub.add_parser("report")
    r.add_argument("--snapshot", required=True)
    c = sub.add_parser("compare-v1-v2", help="item-by-item v1 / v2 reconciliation of one raw same-window read")
    c.add_argument("--raw", required=True)
    c.add_argument("--write", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "compare-v1-v2":
        doc = {"schema": "aadistill.provider_billing_v1_v2/v1", "raw": a.raw,
               "raw_sha256": hashlib.sha256(Path(a.raw).read_bytes()).hexdigest(),
               **compare_v1_v2(json.loads(Path(a.raw).read_text()))}
        Path(a.write).write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps({k: doc[k] for k in ("totals", "pods_only_in_v2", "pods_only_in_v1", "pods_equal")}, indent=1))
        return 0
    if a.cmd == "fetch":
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from aadistill.infrastructure.provider import read_api_key
        key = os.environ.get("RUNPOD_API_KEY") or read_api_key(
            os.path.expanduser(a.runpod_config))
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(fetch(key, a.start, a.end), indent=1) + "\n")
        print(out)
        return 0
    print(json.dumps(report(REPO_ROOT, Path(a.snapshot).resolve()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
