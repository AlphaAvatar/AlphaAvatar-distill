"""Storage option A for depth_margin_selection: move two kept relay objects to the dev box. $0 GPU.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/maintenance/consolidation/relocate_dms_option_a.py            # dry run: live checks, the plan
        ... --fetch      # each object into the dev box's store, every file re-hashed on the disk, read back, registered
        ... --retire     # after --fetch, with no pod on the account: re-hashed again, tombstone FIRST, relay copy
                         # removed, confirmed absent, the local copy re-hashed once more
        ... --dms-final ARM RUN_ID [--fetch | --retire]   # one DMS training final, the same procedure

The maintainer's brief of 2026-12-04 (eighth round, storage option A) authorizes exactly this: the V2-D final
(b5d60710..., DMR1 variant 2) and the v1-new training-pre init (1d556a8d..., DMR1 arm depth_merge_split) move from the
relay to the dev box, in order: download -> full manifest and hashes -> location and retention registered -> migration
record and tombstone -> relay copy deleted -> re-checked. Every weight byte stays kept: only where it is kept changes.
Nothing else is touched (`relocate_relay_finals.py`'s procedure, for these two objects).

Each object's manifest is its sealed record (committed evidence): every file at its relay prefix by sha256, the pointer
excepted. `--retire` refuses while a pod exists: the relay's permanent LFS deletion rewrites the repository's history,
which a session committing to the same repository must not race.

The same brief: 「每个新的 DMS final 在会话完成后转到开发机并保留」 -- ``--dms-final`` applies the identical
procedure to one arm's final from its training session's sealed record (``runs/<run>/evidence/<unit>/final.json``),
registered in ``logs/stages/stage-1/depth_margin_selection/storage/finals_<arm>.json``.

Records: the object's retention record (the V2-D final's existing ``finals_depth_loop_kept.json`` entry; a new one of
the same schema for the v1-new init) becomes a dev-box entry with ``relocated``; the project's tombstones get one entry
per relay copy; ``logs/stages/stage-1/depth_margin_selection/storage/relocation_option_a.json`` records each step.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

GIB = 2 ** 30
DECISION = ("maintainer brief 2026-12-04 (eighth round, review of 442147a3), storage option A: 「将 V2-D final "
            "b5d60710… 从 relay 迁到开发机；将 v1-new 初始化 1d556a8d… 从 relay 迁到开发机……迁移必须依次完成：下载 → "
            "核对完整清单与哈希 → 更新位置和保留登记 → 写迁移记录及 tombstone → 删除 relay 副本 → 复查。全部权重字节继续保留。」")
RECORD = REPO / "logs/stages/stage-1/depth_margin_selection/storage/relocation_option_a.json"
TOMBSTONES = REPO / "logs/maintenance/inventories/checkpoint_tombstones.json"
#: what the disk keeps free after each fetch: a training session's evidence bound and the shared disk's margin
SHARED_DISK_MARGIN = 2 * GIB
OBJECTS = {
    "v2d_final": {
        "name": "V2-D final (DMR1 variant 2, arm depth_loop_kept, seed 20260726; fp32, 16 blocks)",
        "sealed": "logs/stages/stage-1/depth_recurrence/runs/dmr1_loop_train_20261129_142639/evidence/"
                  "depth_loop_kept-s20260726/final.json", "key": None,
        "retention": "logs/stages/stage-1/depth_recurrence/storage/finals_depth_loop_kept.json",
        "product": "depth_loop_kept-s20260726/final", "store": "~/aad-artifacts/stage1_depth_recurrence",
        "weights": "model.safetensors", "config": "config.json", "sha256_prefix": "b5d60710",
        "producer_run": "dmr1_loop_train_20261129_142639", "experiment": "DMR1 V2 (depth_recurrence)",
        "results": "logs/stages/stage-1/depth_recurrence/results/recurrence_seed20260726.json"},
    "v1new_init": {
        "name": "v1-new training-pre init (DMR1 arm depth_merge_split; V2-M's base; bf16, 18 blocks)",
        "sealed": "logs/stages/stage-1/depth_merge/runs/dmr1_split_build_20261128_171251/evidence/depth_merge_split/"
                  "records/relay.json", "key": "init",
        "retention": "logs/stages/stage-1/depth_merge/storage/init_depth_merge_split.json",
        "product": "depth_merge_split/init", "store": "~/aad-artifacts/stage1_depth_merge",
        "weights": "init/model.safetensors", "config": "init/config.json", "sha256_prefix": "1d556a8d",
        "producer_run": "dmr1_split_build_20261128_171251", "experiment": "DMR1 v1-new (depth_merge_split)",
        "results": "logs/stages/stage-1/depth_merge/results/split_seed20260726.json"},
}


DMS_DECISION = ("maintainer brief 2026-12-04 (eighth round), storage option A: 「每个新的 DMS final 在会话完成后转到开发机"
                "并保留……下载 → 核对完整清单与哈希 → 更新位置和保留登记 → 写迁移记录及 tombstone → 删除 relay 副本 → 复查。"
                "全部权重字节继续保留。」")
DMS_SEED = 20260726


def dms_final(arm: str, run_id: str) -> dict:
    """One DMS arm's trained final as a relocation object: its sealed record names the bytes (the brief names no hash
    in advance, so the prefix is the sealed record's own and the check is that the record is the verified one)."""
    from stages.depth_margin_selection.common import ARMS
    if arm not in ARMS:
        raise SystemExit(f"{arm!r} is not a DMS arm ({ARMS})")
    unit = f"{arm}-s{DMS_SEED}"
    sealed = f"logs/stages/stage-1/depth_margin_selection/runs/{run_id}/evidence/{unit}/final.json"
    rec = json.loads((REPO / sealed).read_text())
    return {"name": f"DMS {arm} final (seed {DMS_SEED}; fp32, 16 layers)", "sealed": sealed, "key": None,
            "retention": f"logs/stages/stage-1/depth_margin_selection/storage/finals_{arm}.json",
            "product": f"{unit}/final", "store": "~/aad-artifacts/stage1_depth_margin_selection",
            "weights": "model.safetensors", "config": "config.json",
            "sha256_prefix": rec["files_sha256"]["model.safetensors"][:8], "producer_run": run_id,
            "experiment": "depth_margin_selection (DMS)", "decision": DMS_DECISION,
            "results": f"logs/stages/stage-1/depth_margin_selection/runs/{run_id}/evidence/{unit}"}


#: depth_residual_selection (maintainer 2026-12-04, third brief): D's old init relocated relay -> dev box after
#: depth_margin_selection closes out and the uv cache is cleared; kept (not retired), its identity unchanged
DRS_DECISION = ("maintainer brief 2026-12-04 (third round of depth_residual_selection, review of d1ce6c28): 「为补足训练期间"
                "的 relay 峰值空间，批准在 DMS 全部完成并收尾后，迁移 D 的旧初始化，即 model.safetensors 哈希以 76c8ca19… 开头的 "
                "SOB1 depth-only 初始化……这是迁移并保留权重，不退役 D 初始化这个逻辑产物。」")
D_INIT = {
    "name": "D's init (SOB1 depth_only training-pre init; bf16, 16 teacher blocks)",
    "sealed": "logs/stages/stage-1/single_operator_budget/runs/sob1_phase1_20261119_194259/evidence/depth_only/"
              "init_record.json", "key": "relay.init",
    "retention": "logs/stages/stage-1/single_operator_budget/storage/init_depth_only.json",
    "product": "depth_only/init", "store": "~/aad-artifacts/stage1_single_operator_budget",
    "weights": "init/model.safetensors", "config": "init/config.json", "sha256_prefix": "76c8ca19",
    "producer_run": "sob1_phase1_20261119_194259", "experiment": "SOB1 (single_operator_budget): D's init",
    "results": "logs/stages/stage-1/single_operator_budget/runs/sob1_phase1_20261119_194259/evidence/depth_only/"
               "init_record.json",
    "decision": DRS_DECISION,
    "record": "logs/stages/stage-1/depth_residual_selection/storage/relocation_d_init.json",
    "tombstone_prefix": "relay_drs_d_init",
    "reason": ("relocation to the dev box (depth_residual_selection's storage decision): D's init is kept on the dev box, "
               "verified file by file and registered; the relay copy is redundant and its room is the residual arm's "
               "training save-point rotation")}


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def reserve_bytes() -> int:
    from stages.depth_merge import launch as DL
    from stages.depth_merge import session as DS
    return int(max(DS.evidence_bound_gib(k, DL.VARIANT) for k in DL.VARIANT.kinds) * GIB) + SHARED_DISK_MARGIN


def manifest(o: dict) -> tuple[dict, dict]:
    """(the sealed relay record, its files without the pointer): verified, the weights' sha256 the decision's."""
    from stages.teacher_parent_initialization import relay as R
    doc = json.loads((REPO / o["sealed"]).read_text())
    rec = doc
    for k in (o["key"] or "").split(".") if o["key"] else ():
        rec = rec[k]
    files = {k: v for k, v in rec["files_sha256"].items() if k != R.POINTER}
    if not rec.get("verified") or not files.get(o["weights"], "").startswith(o["sha256_prefix"]):
        raise SystemExit(f"{o['name']}: the sealed record is not the verified {o['sha256_prefix']}... object")
    ret = REPO / o["retention"]
    if ret.is_file():
        entry = (json.loads(ret.read_text())["products"]).get(o["product"]) or {}
        if entry and (entry.get("files_sha256") != files or entry.get("prefix") != rec["prefix"]):
            raise SystemExit(f"{o['name']}: the sealed record and the retention record disagree")
    return rec, files


def dest_of(o: dict, rec: dict) -> Path:
    return Path(os.path.expanduser(o["store"])) / o["product"] / rec["prefix"].rsplit("/", 1)[-1]


def relay_check(rec: dict, files: dict) -> dict:
    from stages.single_operator_budget import launch as L
    want = {f"{rec['prefix']}/{k}": v for k, v in files.items()}
    got = L._lfs_sha(list(want))
    bad = sorted(q for q, v in want.items() if q not in got or (q.endswith(".safetensors") and got[q] != v))
    return {"paths": len(want), "present": sum(q in got for q in want), "weights_lfs_sha256_match": not bad,
            "problems": bad, "utc": utc()}


def readable(dest: Path, files: dict, o: dict) -> dict:
    """Every file's sha256 the manifest's, the safetensors header parsed, one tensor loaded finite, the config parsed."""
    import torch
    from safetensors import safe_open
    from shared import study_engineering as SE
    on_disk = {k: (SE.sha256_file(dest / k) if (dest / k).is_file() else None) for k in files}
    out = {"files_on_disk_sha256": on_disk, "sha256_match": on_disk == files}
    with safe_open(str(dest / o["weights"]), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        shapes = {k: list(f.get_slice(k).get_shape()) for k in keys}
        dtypes = sorted({str(f.get_slice(k).get_dtype()) for k in keys})
        probe = min(keys, key=lambda k: int(torch.tensor(shapes[k]).prod()) if shapes[k] else 1)
        t = f.get_tensor(probe)
    cfg = json.loads((dest / o["config"]).read_text())
    out.update(n_tensors=len(keys), n_elements=int(sum(int(torch.tensor(s).prod()) if s else 1 for s in shapes.values())),
               dtypes=dtypes, probe_tensor=probe, probe_finite=bool(torch.isfinite(t).all().item()),
               config={k: cfg.get(k) for k in ("model_type", "num_hidden_layers", "hidden_size", "torch_dtype")},
               utc=utc())
    out["ok"] = bool(out["sha256_match"] and out["probe_finite"] and keys)
    return out


def _record(path: Path = RECORD) -> dict:
    if Path(path).is_file():
        return json.loads(Path(path).read_text())
    return {"schema": "aadistill.stage1.depth_margin_selection.relocation/v1", "decision": DECISION,
            "procedure": "download -> full manifest and hashes -> location and retention registered -> migration record "
                         "and tombstone -> relay copy deleted -> re-checked", "objects": {}}


def _save(doc: dict, path: Path = RECORD) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc["updated_utc"] = utc()
    Path(path).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def _record_path(objects: dict) -> Path:
    """The migration record the objects write: one per decision (option A's, or an object's own)."""
    paths = {REPO / o["record"] if o.get("record") else RECORD for o in objects.values()}
    if len(paths) != 1:
        raise SystemExit("objects of different decisions are relocated in separate calls")
    return paths.pop()


def _retention(o: dict) -> dict:
    p = REPO / o["retention"]
    if p.is_file():
        return json.loads(p.read_text())
    return {"schema": "aadistill.stage1.single_operator_budget.local/v1", "store": os.path.expanduser(o["store"]),
            "products": {}, "status": "COMPLETE", "expected_products": [o["product"]], "last_run": o["producer_run"]}


def plan(objects: dict = OBJECTS) -> dict:
    rows, total = [], 0
    for name, o in objects.items():
        rec, files = manifest(o)
        dest = dest_of(o, rec)
        need = sum(int(rec["bytes"][k]) for k in files if not (dest / k).is_file())
        total += need
        rows.append({"object": name, "prefix": rec["prefix"], "dest": str(dest), "files": sorted(files),
                     "bytes": sum(int(rec["bytes"][k]) for k in files), "to_fetch_bytes": need,
                     "relay": relay_check(rec, files)})
    store = Path(os.path.expanduser("~/aad-artifacts"))
    free = shutil.disk_usage(store).free
    return {"objects": rows, "free_gib": round(free / GIB, 2), "to_fetch_gib": round(total / GIB, 2),
            "reserve_gib": round(reserve_bytes() / GIB, 2), "free_after_gib": round((free - total) / GIB, 2),
            "fits": free - total >= reserve_bytes(), "utc": utc()}


def fetch(objects: dict = OBJECTS) -> dict:
    from stages.teacher_parent_initialization import relay as R
    rp = _record_path(objects)
    log = _record(rp)
    if rp != RECORD:
        log.update(decision=next(iter(objects.values()))["decision"])
    out = {}
    for name, o in objects.items():
        rec, files = manifest(o)
        dest = dest_of(o, rec)
        ret = _retention(o)
        entry = ret["products"].get(o["product"]) or {}
        if entry.get("kept_on") == "dev_box" and (entry.get("readable") or {}).get("ok"):
            out[name] = "already on the dev box, verified"
            continue
        before = relay_check(rec, files)
        if not before["weights_lfs_sha256_match"] or before["present"] != before["paths"]:
            raise SystemExit(f"{name}: the relay copy is not as recorded: {before}")
        need = sum(int(rec["bytes"][k]) for k in files if not (dest / k).is_file())
        free = shutil.disk_usage(dest.parent if dest.parent.exists() else Path(os.path.expanduser("~"))).free
        if free - need < reserve_bytes():
            raise SystemExit(f"{name}: {need / GIB:.2f} GiB to fetch, {free / GIB:.2f} GiB free, reserve "
                             f"{reserve_bytes() / GIB:.2f} GiB: no room")
        dest.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        got = R.get({**rec, "files_sha256": files}, dest)
        rd = readable(dest, files, o)
        if not rd["ok"]:
            raise SystemExit(f"{name}: the local copy does not read back as the manifest: {rd}")
        ret["products"][o["product"]] = {
            "kept_on": "dev_box", "path": str(dest), "files_sha256": files,
            "files_on_disk_sha256": rd["files_on_disk_sha256"], "verified": True, "relay": rec["relay"],
            "prefix": rec["prefix"], "producer_run": o["producer_run"],
            "fetched": {**got, "seconds": round(time.time() - t0, 1), "free_bytes_before": free, "fetched_bytes": need},
            "readable": {k: v for k, v in rd.items() if k != "files_on_disk_sha256"},
            "relocated": {"from": "relay", "decision": o.get("decision", DECISION), "relay_check_before": before,
                          "utc": utc(),
                          "relay_copy": "kept until --retire"},
            "checked": "every file of the sealed manifest re-hashed on the dev box's disk; the safetensors header and "
                       "one tensor read back; the config parsed"}
        ret["checked_utc"] = utc()
        (REPO / o["retention"]).write_text(json.dumps(ret, indent=1) + "\n")
        log["objects"].setdefault(name, {}).update(
            name=o["name"], sealed=o["sealed"], prefix=rec["prefix"], files_sha256=files,
            bytes={k: int(rec["bytes"][k]) for k in files}, dest=str(dest), retention=o["retention"],
            fetched={"utc": utc(), "seconds": round(time.time() - t0, 1), "relay_check_before": before,
                     "readable": {k: v for k, v in rd.items() if k != "files_on_disk_sha256"}})
        _save(log, rp)
        out[name] = {"dest": str(dest), "seconds": round(time.time() - t0, 1),
                     "free_gib_after": round(shutil.disk_usage(dest).free / GIB, 2)}
    return out


def retire(objects: dict = OBJECTS) -> dict:
    from shared import study_engineering as SE
    from stages.single_operator_budget import launch as L
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    pos = SE.live_position(REPO)
    if pos.get("account_pods"):
        raise SystemExit(f"REFUSED: {len(pos['account_pods'])} pod(s) exist; a session may be committing to the relay")
    rp = _record_path(objects)
    log = _record(rp)
    out = {}
    for name, o in objects.items():
        rec, files = manifest(o)
        ret = _retention(o)
        entry = ret["products"].get(o["product"]) or {}
        if (entry.get("relocated") or {}).get("relay_copy", {}) and isinstance(entry["relocated"]["relay_copy"], dict) \
                and entry["relocated"]["relay_copy"].get("retired"):
            out[name] = "retired already"
            continue
        if entry.get("kept_on") != "dev_box" or not (entry.get("readable") or {}).get("ok"):
            raise SystemExit(f"{name}: not verified on the dev box (run --fetch first); its relay copy stays")
        here = {k: SE.sha256_file(Path(entry["path"]) / k) for k in files}
        if here != files:
            raise SystemExit(f"{name}: the dev box's copy does not re-hash to the record now; its relay copy stays")
        size = sum(int(rec["bytes"][k]) for k in files)
        tid = f"{o.get('tombstone_prefix', 'relay_dms_option_a_' + name)}_{files[o['weights']][:16]}"
        tomb = {
            "canonical_id": tid, "historical_paths": [f"{rec['prefix']}/{k}" for k in sorted(files)],
            "store": "relay", "relay_path": rec["prefix"], "retention_tier": "REDUNDANT_REMOTE_COPY",
            "experiment": o["experiment"], "scientific_role": f"{o['name']}: the relay COPY; the dev box keeps the copy",
            "weights_sha256": files.get(o["weights"]), "config_sha256": files.get(o["config"]),
            "architecture": None, "size_bytes": size, "size_human": f"{size / GIB:.3f} GiB", "n_files": len(files),
            "members": [{"path": f"{rec['prefix']}/{k}", "sha256": v} for k, v in sorted(files.items())],
            "deletion_criterion": "byte_identical_duplicate",
            "deletion_criterion_meaning": "byte-identical to a copy that survives",
            "same_hash_copies": [{"location": entry["path"], "kind": "local",
                                  "verified": "every file re-hashed to the sealed record just before the removal"}],
            "canonical_surviving_evidence": entry["path"], "frozen_results_location": o["results"],
            "reason_physical_weights_deleted": o.get("reason") or (
                "relocation to the dev box (depth_margin_selection storage option A): the object is kept on the dev "
                "box, verified file by file and registered; the relay copy is redundant and its room is the DMS "
                "training sessions' save-point rotation"),
            "maintainer_decision": o.get("decision", DECISION), "tombstone_written_utc": utc(), "deleted_utc": None}
        t_doc = json.loads(TOMBSTONES.read_text())
        prior = next((x for x in t_doc["tombstones"] if x["canonical_id"] == tid), None)
        if prior is not None and any(prior.get(k) != tomb[k] for k in ("relay_path", "weights_sha256", "members")):
            raise SystemExit(f"{name}: tombstone {tid} exists for other bytes; nothing is removed")
        if prior is None:
            L.write_tombstone(tomb, TOMBSTONES)                  #: first: the tombstone, before any byte goes
        log["objects"].setdefault(name, {})["tombstone"] = {"id": tid, "written_utc": utc()}
        _save(log, rp)
        there = relay_check(rec, files)
        got = R.run_online("remove", {"record": TD.with_pointer(rec),
                                      "message": f"{o['name']}: a redundant relay copy (tombstone {tid})"},
                           timeout_s=3600)
        ok = bool(got.get("verified_absent"))
        after = relay_check(rec, files)
        local_after = {k: SE.sha256_file(Path(entry["path"]) / k) for k in files}
        t_doc = json.loads(TOMBSTONES.read_text())
        e = next(x for x in t_doc["tombstones"] if x["canonical_id"] == tid)
        att = [*((e.get("deletion") or {}).get("attempts") or []),
               {"utc": utc(), "verified_absent": ok, "relay_paths_present_after": after["present"],
                "error": got.get("error")}]
        e.update(deleted_utc=(e.get("deleted_utc") or utc()) if ok else None,
                 deletion={"status": "DELETED" if ok else "PENDING", "attempts": att,
                           "relay_remove": {k: got.get(k) for k in ("removed_paths", "lfs_left", "paths_left",
                                                                     "shared_oids_kept", "freed_bytes", "error")}})
        TOMBSTONES.write_text(json.dumps(t_doc, indent=1, ensure_ascii=False) + "\n")
        entry["relocated"]["relay_copy"] = ({"retired": True, "tombstone": tid, "freed_bytes": got.get("freed_bytes"),
                                             "utc": utc()} if ok else {"retired": False, "error": got.get("error")})
        ret["checked_utc"] = utc()
        (REPO / o["retention"]).write_text(json.dumps(ret, indent=1) + "\n")
        log["objects"][name]["removal"] = {
            "relay_check_before": there, "relay_remove": {k: got.get(k) for k in ("removed_paths", "lfs_objects_deleted",
                                                                                   "lfs_left", "paths_left",
                                                                                   "shared_oids_kept", "freed_bytes",
                                                                                   "verified_absent", "error")},
            "recheck": {"relay_paths_present_after": after["present"], "local_sha256_match": local_after == files,
                        "utc": utc()}}
        _save(log, rp)
        if not (ok and after["present"] == 0 and local_after == files):
            raise SystemExit(f"{name}: the removal did not verify ({got.get('error')}); see {rp}")
        out[name] = log["objects"][name]["removal"]["recheck"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--retire", action="store_true")
    ap.add_argument("--dms-final", nargs=2, metavar=("ARM", "RUN_ID"))
    ap.add_argument("--d-init", action="store_true", help="D's old init (depth_residual_selection's decision)")
    a = ap.parse_args(argv)
    objects = ({f"dms_final_{a.dms_final[0]}": dms_final(*a.dms_final)} if a.dms_final
               else {"d_init": D_INIT} if a.d_init else OBJECTS)
    if a.fetch:
        print(json.dumps({"fetch": fetch(objects)}, indent=1))
    elif a.retire:
        print(json.dumps({"retire": retire(objects)}, indent=1))
    else:
        print(json.dumps(plan(objects), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
