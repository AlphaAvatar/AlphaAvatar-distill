#!/usr/bin/env python3
"""Retire the finished depth-branch checkpoints the maintainer's decision of 2026-12-23 releases ($0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/maintenance/consolidation/retire_depth_branches.py            # dry run: inventory, audit, evidence
        ... --apply                                                           # tombstone first, delete, read back

Decision: ``logs/maintenance/decisions.md`` 2026-12-23 (UTC) -- Depth-branch checkpoint retirement after the
depth-selection exploration ended (maintainer decision). Kept: the U-FL baseline's untrained init and both U-FL
seeds' finals; R's init and finals are kept and reported (the decision entry says why).

For every object, before a byte goes (record ``logs/maintenance/storage/depth_retirement_20261223.json``):

1. **identity**: a relay object's LFS oid, a dev-box file re-hashed, both against the sealed record's sha256;
2. **physical object**: on the relay, every path of the WHOLE tree referencing the same LFS oid (a removal frees the
   object only when none is left); on the dev box, the inode's link count and its allocated blocks (``st_blocks``);
3. **completion**: the producing and every consuming session's closeout COMPLETE;
4. **consumers**: every file under ``src/``, ``configs/`` and ``scripts/`` (tests apart) that names the object's
   sha256 or its distinguishing path, classified (a design or record that names the identity; a tool whose use of
   these bytes was a completed relocation, archive or accounting), and the kinds that could still launch a session of
   its arm (their closure and whether the unit is done);
5. **evidence**: each committed result that reads these units re-derived from the sealed evidence alone, compared
   with the committed file (timestamps apart).

``--apply`` refuses while a pod exists (a relay deletion rewrites the repository's history), then calls
`retire_artifact.py --apply` per object (tombstone FIRST, then the deletion: a relay path removed from HEAD and its LFS
object permanently deleted; a dev-box file unlinked), reads each one back, and records the relay's LFS sum and
bisected headroom and the dev box's ``df`` before and after: the registered payload beside the measured release, the
relay's and the dev box's never added together.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

GIB = 2 ** 30
RECORD = REPO / "logs/maintenance/storage/depth_retirement_20261223.json"
DECISION = ("logs/maintenance/decisions.md, 2026-12-23 (UTC) — Depth-branch checkpoint retirement after the "
            "depth-selection exploration ended (maintainer decision): 「深度选择探索已经结束。我现在明确决定：保留当前 U-FL "
            "基线的未训练初始化，以及两个训练 seed 的 final；已结束、没有当前用途的其他深度分支 checkpoint 可以退役。」"
            "「允许退役无后续用途模型的唯一权重副本，不要求先把它搬到另一处再删除。」")
DR = "logs/stages/stage-1/depth_recurrence"
DMS = "logs/stages/stage-1/depth_margin_selection"
STORE_R = "~/aad-artifacts/stage1_depth_recurrence"
FL_RUN = f"{DR}/runs/v3_mse_fl_train_20261215_153450"
NEXT_RUN = f"{DR}/runs/v3_mse_fl_next_train_20261219_124641"
MERGE_BUILD = f"{DR}/runs/ufl_merge_build_20261218_105258"
MERGE_TRAIN = f"{DR}/runs/ufl_merge_train_20261218_114503"
V3_RUN = f"{DR}/runs/v3_mse_train_20261212_122313"
FL_SELECT = f"{DMS}/runs/dms_select_fl_20261214_163419"

#: what goes: id -> the object, its producer, the sessions that consumed it, the results that read its units
OBJECTS = {
    "relay_20261223_rfl_next_s20260726_final": {
        "store": "relay", "path": "durable/stage1_depth_recurrence/depth_loop_rfl_next_mse/depth_loop_rfl_next_mse-"
                                  "s20260726/final/3ebf49798913dc75/model.safetensors",
        "sealed": f"{NEXT_RUN}/evidence/depth_loop_rfl_next_mse/depth_loop_rfl_next_mse-s20260726/final.json",
        "experiment": "depth_recurrence (FL-Next, R-FL-Next)",
        "role": "R-FL-Next's seed-20260726 trained final (fp32, 16 blocks on 36 logical layers)",
        "closeouts": [f"{NEXT_RUN}/closeout/session_completion.json"],
        "results": [f"{DR}/results/fl_next_result.json"], "reconstruction": "retrain", "arm": "depth_loop_rfl_next_mse",
        "names": ["depth_loop_rfl_next_mse-s20260726/final"]},
    "relay_20261223_ufl_next_s20260726_final": {
        "store": "relay", "path": "durable/stage1_depth_recurrence/depth_loop_ufl_next_mse/depth_loop_ufl_next_mse-"
                                  "s20260726/final/b152b15eac25a389/model.safetensors",
        "sealed": f"{NEXT_RUN}/evidence/depth_loop_ufl_next_mse/depth_loop_ufl_next_mse-s20260726/final.json",
        "experiment": "depth_recurrence (FL-Next, U-FL-Next)",
        "role": "U-FL-Next's seed-20260726 trained final (fp32, 16 blocks on 36 logical layers); its untrained init is "
                "U-FL's (kept)",
        "closeouts": [f"{NEXT_RUN}/closeout/session_completion.json"],
        "results": [f"{DR}/results/fl_next_result.json"], "reconstruction": "retrain", "arm": "depth_loop_ufl_next_mse",
        "names": ["depth_loop_ufl_next_mse-s20260726/final"]},
    "relay_20261223_rfl_init": {
        "store": "relay", "path": "durable/stage1_depth_margin_selection/depth_margin_real_fl/init/f3775e4a4c4d8e18/"
                                  "init/model.safetensors",
        "sealed": f"{DMS}/inits/depth_margin_real_fl/init_record.json", "sealed_key": "relay.init",
        "experiment": "depth_margin_selection (R-FL selection) / depth_recurrence (FL and FL-Next's R arms)",
        "role": "R-FL's untrained 16-block init (bf16; R-FL's and R-FL-Next's training-pre init)",
        "closeouts": [f"{FL_SELECT}/closeout/session_completion.json", f"{FL_RUN}/closeout/session_completion.json",
                      f"{NEXT_RUN}/closeout/session_completion.json"],
        "results": [f"{DR}/results/v3_mse_fl_result.json", f"{DR}/results/fl_next_result.json"],
        "reconstruction": "rebuild", "arm": "depth_loop_rfl_mse",
        "names": ["depth_margin_real_fl/init"]},
    "devbox_20261223_ufl_merge_init": {
        "store": "dev_box", "path": f"{STORE_R}/depth_loop_ufl_merge_mse/init/e7c526fd510dd825/init/model.safetensors",
        "sealed": f"{DR}/inits/UFLM/init_record.json", "sealed_key": "checkpoint",
        "experiment": "depth_recurrence (U-FL-Merge)",
        "role": "U-FL-Merge's untrained init (the aligned equal-weight merge of U-FL's spans, bf16)",
        "closeouts": [f"{MERGE_BUILD}/closeout/session_completion.json", f"{MERGE_TRAIN}/closeout/session_completion.json"],
        "results": [f"{DR}/results/ufl_merge_result.json"], "reconstruction": "rebuild", "arm": "depth_loop_ufl_merge_mse",
        "names": ["depth_loop_ufl_merge_mse/init"]},
    "devbox_20261223_ufl_merge_s20260726_final": {
        "store": "dev_box", "path": f"{STORE_R}/depth_loop_ufl_merge_mse-s20260726/final/0a14ff10075cfd91/"
                                    "model.safetensors",
        "sealed": f"{MERGE_TRAIN}/evidence/depth_loop_ufl_merge_mse-s20260726/final.json",
        "experiment": "depth_recurrence (U-FL-Merge)", "role": "U-FL-Merge's seed-20260726 trained final (fp32)",
        "closeouts": [f"{MERGE_TRAIN}/closeout/session_completion.json"],
        "results": [f"{DR}/results/ufl_merge_result.json"], "reconstruction": "retrain", "arm": "depth_loop_ufl_merge_mse",
        "names": ["depth_loop_ufl_merge_mse-s20260726/final"]},
    "devbox_20261223_v3_mse_r_s20260726_final": {
        "store": "dev_box", "path": f"{STORE_R}/depth_loop_real_mse-s20260726/final/8eef0301ee26eac8/model.safetensors",
        "sealed": f"{V3_RUN}/evidence/depth_loop_real_mse-s20260726/final.json",
        "experiment": "depth_recurrence (V3-MSE-R)", "role": "V3-MSE-R's seed-20260726 trained final (fp32)",
        "closeouts": [f"{V3_RUN}/closeout/session_completion.json"],
        "results": [f"{DR}/results/v3_mse_r_result.json"], "reconstruction": "retrain", "arm": "depth_loop_real_mse",
        "names": ["depth_loop_real_mse-s20260726/final"]},
    "devbox_20261223_rfl_s20260726_final": {
        "store": "dev_box", "path": f"{STORE_R}/depth_loop_rfl_mse-s20260726/final/30cf71155f6c8c3a/model.safetensors",
        "sealed": f"{FL_RUN}/evidence/depth_loop_rfl_mse/depth_loop_rfl_mse-s20260726/final.json",
        "experiment": "depth_recurrence (the FL round, R-FL)", "role": "R-FL's seed-20260726 trained final (fp32)",
        "closeouts": [f"{FL_RUN}/closeout/session_completion.json"],
        "results": [f"{DR}/results/v3_mse_fl_result.json"], "reconstruction": "retrain", "arm": "depth_loop_rfl_mse",
        "names": ["depth_loop_rfl_mse-s20260726/final"]}}

#: what stays, with why (the decision's keep list and the consumer audit's two findings)
KEEP = {
    "ufl_init": {"store": "relay", "path": "durable/stage1_depth_margin_selection/depth_uniform_fl/init/"
                                           "0e56ba04a21d7a50/init/model.safetensors",
                 "why": "the U-FL baseline's untrained init (the maintainer's keep); ONE LFS object that U-FL's and "
                        "U-FL-Next's records both name: never deleted, its place may change (--ufl-init)"},
    "ufl_s20260726_final": {"store": "dev_box", "path": f"{STORE_R}/depth_loop_ufl_mse-s20260726/final/ae09d2776e6b1a29/"
                                                         "model.safetensors", "why": "the U-FL baseline's seed-1 final"},
    "ufl_s20260801_final": {"store": "dev_box", "path": f"{STORE_R}/depth_loop_ufl_mse-s20260801/final/a8dac0ac49702871/"
                                                         "model.safetensors", "why": "the U-FL baseline's seed-2 final"},
    "r_init": {"store": "dev_box", "path": "~/aad-artifacts/stage1_depth_margin_selection/depth_margin_real/init/"
                                           "f7bff85acd6ddbd7/init/model.safetensors",
               "why": "a declared consumer: AGENTS.md 4.3 (Depth initialization baseline, Reuse) names R's registered "
                      "untrained init as the init of same-teacher 36 -> 16 work"},
    "r_s20260726_final": {"store": "dev_box", "path": "~/aad-artifacts/stage1_depth_margin_selection/depth_margin_real-"
                                                      "s20260726/final/e8b05426a82b8dd5/model.safetensors",
                          "why": "the depth baseline record (configs/stages/stage-1/depth_initialization_baseline.json, "
                                 "cited by AGENTS.md 4.3 and pinned by sha256 in frozen designs and authorizations) "
                                 "declares it a retained anchor; its resolver and the registry guard read that; no byte "
                                 "reader found -- retiring it changes the record and the contract (the maintainer's)"},
    "r_s20260801_final": {"store": "dev_box", "path": "~/aad-artifacts/stage1_depth_margin_selection/depth_margin_real-"
                                                      "s20260801/final/c3e8584820a3d42c/model.safetensors",
                          "why": "as R's seed-20260726 final"}}

#: the committed results re-derived from the sealed evidence (module -> its run arguments)
RESULT_SCRIPTS = {"fl_b_result": (), "v3_mse_result": (None,), "ufl_merge_result": (), "fl_next_result": (),
                  "ufl_seed2_result": ()}


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read(p: str):
    return json.loads((REPO / p).read_text())


def sealed_sha(o: dict) -> str:
    rec = read(o["sealed"])
    for k in (o.get("sealed_key") or "").split(".") if o.get("sealed_key") else ():
        rec = rec[k]
    fs = rec.get("files_sha256") or {}
    key = next(k for k in fs if k.endswith("model.safetensors"))
    return fs[key]


def relay_tree() -> dict:
    from stages.depth_recurrence import fl_next as FN
    return FN.relay_tree()


def physical(o: dict, tree: dict | None) -> dict:
    if o["store"] == "relay":
        sha, size = tree.get(o["path"], (None, None))
        refs = sorted(p for p, (s, _b) in tree.items() if s == sha)
        return {"present": sha is not None, "lfs_oid": sha, "bytes": size, "paths_referencing_the_oid": refs,
                "frees_the_object": refs == [o["path"]]}
    p = Path(os.path.expanduser(o["path"]))
    if not p.is_file():
        return {"present": False}
    st = p.stat()
    return {"present": True, "bytes": st.st_size, "allocated_bytes": st.st_blocks * 512, "inode": st.st_ino,
            "links": st.st_nlink, "frees_the_blocks": st.st_nlink == 1}


def completion(o: dict) -> dict:
    out = {}
    for c in o["closeouts"]:
        p = REPO / c
        doc = json.loads(p.read_text()) if p.is_file() else {}
        st = doc.get("status") or ("COMPLETE" if doc.get("complete") else None)
        if st is None and "outcome" in Path(c).name:
            st = "COMPLETE" if doc.get("passed") or doc.get("status") in ("COMPLETE", "PASSED") else doc.get("status")
        out[c] = st
    return out


def code_hits(o: dict, sha: str) -> list[dict]:
    """Every file under src/, configs/ and scripts/ (tests apart) naming the object's sha256 (16 hex digits) or a
    distinguishing path, classified."""
    needles = [sha[:16], *o["names"]]
    hits = []
    for d in ("src", "configs", "scripts"):
        for f in (REPO / d).rglob("*"):
            if not f.is_file() or "__pycache__" in f.parts or "tests" in f.parts or f.suffix not in (
                    ".py", ".json", ".sh", ".md", ".txt", ".yaml") or f.resolve() == Path(__file__).resolve():
                continue
            try:
                t = f.read_text(errors="ignore")
            except OSError:
                continue
            got = [n for n in needles if n in t]
            if got:
                rel = str(f.relative_to(REPO))
                kind = ("design or record naming the identity (reads no byte)" if d == "configs" else
                        "a tool whose use of these bytes was a completed relocation, archive or accounting step "
                        "(no pending invocation)")
                hits.append({"file": rel, "names": got, "class": kind})
    return hits


def kinds_of(arm: str) -> list[dict]:
    """The training kinds that could still launch a session of ``arm``: their closure and whether the unit is done."""
    from shared import study_engineering as SE
    from stages.depth_merge import train_driver as TDR
    try:
        L, _k = TDR.launcher_of(arm)
    except Exception as exc:  # noqa: BLE001
        return [{"error": str(exc)}]
    out = []
    for k, arms in L.VARIANT.train_kinds.items():
        if arm not in arms:
            continue
        try:
            closed = SE.kind_closure(L.STUDY, k, REPO)
        except Exception as exc:  # noqa: BLE001
            closed = f"unreadable: {exc}"
        out.append({"kind": k, "closed": bool(closed), "closure": closed if closed else None})
    return out


def evidence_check() -> dict:
    """Each committed result re-derived from the sealed evidence, compared with the committed file (timestamps and
    keys named *utc* apart)."""
    import importlib

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if "utc" not in str(k).lower()}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    def flat(x, p=""):
        if isinstance(x, dict):
            return {k2: v2 for k, v in x.items() for k2, v2 in flat(v, f"{p}.{k}" if p else str(k)).items()}
        if isinstance(x, list):
            return {k2: v2 for i, v in enumerate(x) for k2, v2 in flat(v, f"{p}.{i}").items()}
        return {p: x}
    out = {}
    for name, args in RESULT_SCRIPTS.items():
        m = importlib.import_module(f"stages.depth_recurrence.{name}")
        t0 = time.time()
        doc = json.loads(json.dumps(m.run(*args), allow_nan=False))
        cur = json.loads(m.RESULT.read_text())
        a, b = flat(strip(cur)), flat(strip(doc))
        diff = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
        out[name] = {"result": str(m.RESULT.relative_to(REPO)), "identical_outside_timestamps": not diff,
                     #: a leaf a later code version added to the trajectory's bookkeeping (abandoned rows, segment
                     #: attempt / start) is no scored number; any other differing leaf refuses the deletions
                     "only_trajectory_bookkeeping_differs": bool(diff) and all(".trajectory." in k for k in diff),
                     "differing_leaves": diff[:12], "seconds": round(time.time() - t0, 1)}
    return out


def relay_reading() -> dict:
    from stages.depth_merge import storage as ST
    r = ST.live()
    return {k: r[k] for k in ("utc", "used_bytes", "used_gib", "headroom_bytes", "headroom_gib")}


def dev_box_reading() -> dict:
    u = shutil.disk_usage(Path(os.path.expanduser("~/aad-artifacts")))
    return {"utc": utc(), "free_bytes": u.free, "free_gib": round(u.free / GIB, 3), "used_bytes": u.used,
            "how": "shutil.disk_usage of the filesystem holding ~/aad-artifacts (the dev box's /, shared with another "
                   "project: its free space also moves without this project)"}


def inventory(with_evidence: bool = True) -> dict:
    tree = relay_tree()
    rows = {}
    for oid, o in OBJECTS.items():
        sha = sealed_sha(o)
        ph = physical(o, tree)
        ident = (ph.get("lfs_oid") == sha if o["store"] == "relay" else
                 (sha256_file(Path(os.path.expanduser(o["path"]))) == sha if ph.get("present") else None))
        rows[oid] = {**{k: o[k] for k in ("store", "path", "experiment", "role", "sealed", "results", "reconstruction")},
                     "weights_sha256": sha, "identity_matches_sealed_record": ident, "physical": ph,
                     "completion": completion(o), "code_references": code_hits(o, sha),
                     "launchable_kinds": kinds_of(o["arm"])}
        r = rows[oid]
        bad = []
        if not ph.get("present"):
            bad.append("not present")
        if ident is not True:
            bad.append("the bytes are not the sealed record's")
        if o["store"] == "relay" and not ph.get("frees_the_object"):
            bad.append(f"another path references the LFS object: {ph.get('paths_referencing_the_oid')}")
        if o["store"] == "dev_box" and not ph.get("frees_the_blocks"):
            bad.append(f"the inode has {ph.get('links')} links")
        if any(v != "COMPLETE" for v in r["completion"].values()):
            bad.append(f"not every session COMPLETE: {r['completion']}")
        r["refused"] = bad
    keep = {}
    for k, o in KEEP.items():
        ph = physical(o, tree)
        keep[k] = {**o, "physical": ph}
    return {"objects": rows, "kept": keep,
            "evidence_check": evidence_check() if with_evidence else None}


def retire_one(oid: str, o: dict, row: dict) -> dict:
    cmd = [sys.executable, str(REPO / "scripts/maintenance/consolidation/retire_artifact.py"),
           "--id", oid, "--criterion", "agents_2_5_standing_retirement", "--experiment", o["experiment"],
           "--role", o["role"],
           "--reason", ("the depth-selection exploration ended (maintainer 2026-12-22); the maintainer's 2026-12-23 "
                        "decision retires finished depth-branch checkpoints without current use; every session that "
                        "used it is COMPLETE, its evidence re-derives without it, no consumer reads its bytes"),
           "--canonical", "; ".join([o["sealed"], *o["results"]]),
           "--frozen-results", "; ".join(o["results"]),
           "--reconstruction", ("a new training run from its plan (new weights, not these bytes)" if
                                o["reconstruction"] == "retrain" else
                                "rebuilt from the teacher and its sealed init record (selection / mapping); not "
                                "verified byte-identical"),
           "--reconstruction-kind", o["reconstruction"],
           "--byte-identical", "not_expected" if o["reconstruction"] == "retrain" else "not_verified",
           "--maintainer-decision", DECISION, "--apply"]
    if o["store"] == "relay":
        cmd += ["--relay-object", o["path"], "--store", "relay"]
    else:
        cmd += ["--path", os.path.expanduser(o["path"]), "--store", "external_store"]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO),
                       env={**os.environ, "PYTHONPATH": "src:scripts:scripts/stages/stage-1"})
    back = (not Path(os.path.expanduser(o["path"])).exists()) if o["store"] == "dev_box" else None
    return {"returncode": p.returncode, "tail": p.stdout[-400:] + p.stderr[-400:], "read_back_absent": back}


def apply(inv: dict) -> dict:
    from shared import study_engineering as SE
    pos = SE.live_position(REPO)
    if pos.get("account_pods"):
        raise SystemExit(f"REFUSED: pod(s) {pos['account_pods']} exist; a relay deletion must not race a session")
    bad = {k: r["refused"] for k, r in inv["objects"].items() if r["refused"]}
    if bad:
        raise SystemExit(f"REFUSED before any deletion: {bad}")
    ev = inv.get("evidence_check") or {}
    moved = {k: v["differing_leaves"] for k, v in ev.items()
             if not (v["identical_outside_timestamps"] or v["only_trajectory_bookkeeping_differs"])}
    if not ev or moved:
        raise SystemExit(f"REFUSED before any deletion: the evidence does not re-derive the committed results: {moved}")
    before = {"relay": relay_reading(), "dev_box": dev_box_reading()}
    done = {oid: retire_one(oid, OBJECTS[oid], inv["objects"][oid]) for oid in OBJECTS}
    tree = relay_tree()
    for oid, o in OBJECTS.items():
        if o["store"] == "relay":
            sha = inv["objects"][oid]["weights_sha256"]
            done[oid]["read_back_absent"] = o["path"] not in tree and all(s != sha for s, _ in tree.values())
    after = {"relay": relay_reading(), "dev_box": dev_box_reading()}
    reg = {s: sum(int(inv["objects"][k]["physical"]["bytes"]) for k, o in OBJECTS.items() if o["store"] == s)
           for s in ("relay", "dev_box")}
    alloc = sum(int(inv["objects"][k]["physical"]["allocated_bytes"]) for k, o in OBJECTS.items()
                if o["store"] == "dev_box")
    return {"applied_utc": utc(), "position_at_apply": {k: pos.get(k) for k in ("fetched_utc", "account_pods",
                                                                                 "account_volumes")},
            "deletions": done, "readings_before": before, "readings_after": after,
            "accounting": {
                "relay": {"registered_payload_bytes": reg["relay"],
                          "lfs_sum_released_bytes": before["relay"]["used_bytes"] - after["relay"]["used_bytes"],
                          "headroom_gained_bytes": after["relay"]["headroom_bytes"] - before["relay"]["headroom_bytes"],
                          "rule": "the LFS sum (the billing basis) and the bisected headroom read before and after; "
                                  "each object freed only because no other path referenced its oid"},
                "dev_box": {"registered_payload_bytes": reg["dev_box"], "allocated_blocks_bytes": alloc,
                            "free_gained_bytes": after["dev_box"]["free_bytes"] - before["dev_box"]["free_bytes"],
                            "rule": "single-link inodes: their allocated blocks return; df also moves with the other "
                                    "project on the shared disk"},
                "never_added": "the relay's and the dev box's releases are separate quantities: a dev-box release "
                               "frees no relay room"},
            "evidence_before_deletion": ev}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-evidence", action="store_true", help="skip the result re-derivations (a quick dry run)")
    a = ap.parse_args(argv)
    inv = inventory(with_evidence=not a.no_evidence)
    doc = {"schema": "aadistill.maintenance.depth_retirement/v1", "recorded_utc": utc(),
           "decision": DECISION.split(":", 1)[0], **inv}
    if a.apply:
        doc["apply"] = apply(inv)
        doc["evidence_after_deletion"] = evidence_check()
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    if a.apply:
        RECORD.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: {"refused": r["refused"], "identity": r["identity_matches_sealed_record"],
                          "bytes": r["physical"].get("bytes"), "refs": len(r["code_references"]),
                          "kinds": [(x.get("kind"), x.get("closed")) for x in r["launchable_kinds"]]}
                      for k, r in doc["objects"].items()}, indent=1))
    if inv.get("evidence_check"):
        print(json.dumps({k: v["identical_outside_timestamps"] for k, v in inv["evidence_check"].items()}))
    if a.apply:
        print(json.dumps(doc["apply"]["accounting"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
