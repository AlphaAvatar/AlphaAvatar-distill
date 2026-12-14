#!/usr/bin/env python3
"""Retire relay transport objects nothing reads any more, from a reviewed candidate table. $0.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/maintenance/consolidation/retire_relay_transfer.py --table <table.json>            # dry run
        ... --execute                                                                               # tombstone, delete

A transport object is a relay copy a session staged for a pod -- a resume archive, a training pack, a pilot tarball --
whose session is over. The table (committed beside the decision, e.g. ``logs/maintenance/storage/
relay_transfer_cleanup_<date>.json``) names each object by path AND by its exact LFS ``file_oid``, with its category,
the reason it is retired and the consumer audit; an object whose bytes have another copy names that copy
(``local_primary``), re-hashed here at the moment of deletion. Re-derived here, whatever the table says:

* no pod exists on the account (a session may be reading or committing; the permanent deletion rewrites history);
* the object is on the relay at that path with that ``file_oid`` (else nothing is done for it);
* it is not under a protected prefix (wheelhouses, permanent controls, the canonical init, durable weights);
* a named local primary re-hashes to the ``file_oid``.

The tombstone (``tombstones`` in the table's own record, path, size, sha256, reason) is written BEFORE the deletion;
`relay.remove` deletes the path and permanently deletes the LFS object (an object another kept path still references
is kept and reported); the relay listing is read back. The table records each result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

#: never removed here, whatever a table says
PROTECTED_PREFIXES = ("transfer/wheelhouse_", "permanent_controls/", "stage1/qwen3_0p6b_init_v0/",
                      "stage3_recovery_corpus_v2/ladder_", "durable/")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def problems(row: dict, info: dict | None) -> list[str]:
    bad = []
    if any(row["path"].startswith(p) for p in PROTECTED_PREFIXES):
        bad.append("under a protected prefix")
    if info is None:
        bad.append("not on the relay at this path")
    elif info.get("lfs_sha256") != row["file_oid"]:
        bad.append(f"the relay's object is {info.get('lfs_sha256')}, not the table's {row['file_oid']}")
    lp = row.get("local_primary")
    if lp:
        p = Path(lp) if Path(lp).is_absolute() else REPO / lp
        if not p.is_file() or sha256(p) != row["file_oid"]:
            bad.append(f"the local primary {lp} does not re-hash to the object")
    for k in ("category", "reason", "consumer_audit"):
        if not row.get(k):
            bad.append(f"no {k}")
    return bad


def relay_infos(paths: list[str]) -> dict:
    from huggingface_hub import HfApi
    from shared.deployment import MAIN_RELAY
    from stages.teacher_parent_initialization import relay as R
    api = HfApi(token=R._token())
    out = {}
    for i in api.get_paths_info(MAIN_RELAY, paths, repo_type="model"):
        lfs = getattr(i, "lfs", None)
        out[i.path] = {"size": getattr(i, "size", None), "lfs_sha256": getattr(lfs, "sha256", None)}
    return out


def run(table: Path, execute: bool) -> dict:
    from shared import study_engineering as SE
    from shared.deployment import MAIN_RELAY
    from stages.teacher_parent_initialization import relay as R
    doc = json.loads(table.read_text())
    if execute:
        pos = SE.live_position(REPO)
        if pos.get("account_pods"):
            raise SystemExit(f"REFUSED: {len(pos['account_pods'])} pod(s) exist; nothing is removed")
    infos = relay_infos([r["path"] for r in doc["objects"]])
    out = {"checked_utc": utc(), "objects": []}
    for row in doc["objects"]:
        bad = problems(row, infos.get(row["path"]))
        res = {"path": row["path"], "file_oid": row["file_oid"], "problems": bad}
        if bad or not execute:
            out["objects"].append(res)
            continue
        tomb = {"path": row["path"], "file_oid": row["file_oid"], "size_bytes": infos[row["path"]]["size"],
                "category": row["category"], "reason": row["reason"], "consumer_audit": row["consumer_audit"],
                "local_primary": row.get("local_primary"), "decision": doc["decision"], "written_utc": utc(),
                "deleted_utc": None}
        doc.setdefault("tombstones", []).append(tomb)
        table.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")      #: first: the tombstone
        prefix, name = row["path"].rsplit("/", 1)
        got = R.run_online("remove", {"record": {"relay": MAIN_RELAY, "prefix": prefix,
                                                 "files_sha256": {name: row["file_oid"]}},
                                      "message": f"retire a transport object: {row['category']} ({row['path']})"},
                           timeout_s=1800)
        tomb.update(deleted_utc=utc() if got.get("verified_absent") else None,
                    removal={k: got.get(k) for k in ("removed_paths", "lfs_objects_deleted", "freed_bytes",
                                                     "shared_oids_kept", "paths_left", "lfs_left", "verified_absent",
                                                     "error")})
        table.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        res["removal"] = tomb["removal"]
        out["objects"].append(res)
    doc["last_run"] = {"utc": utc(), "execute": execute,
                       "freed_bytes": sum(int((o.get("removal") or {}).get("freed_bytes") or 0) for o in out["objects"]),
                       "refused": [o["path"] for o in out["objects"] if o["problems"]]}
    if execute:
        table.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    out["summary"] = doc["last_run"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    t = Path(a.table) if Path(a.table).is_absolute() else REPO / a.table
    print(json.dumps(run(t, a.execute), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
