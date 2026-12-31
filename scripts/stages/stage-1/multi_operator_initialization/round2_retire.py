#!/usr/bin/env python3
"""MOI round 2's relay room for the three-pod parallel training: superseded historical weights retired before any pod
starts (maintainer brief 2026-12-31, third: 「可以主动退役一些已经过时、被新实验淘汰、没有后续消费者的历史 checkpoint」),
FAA's untrained Q24 init kept and moved to the dev box (`round2_relocate`-style relocation, the verified tool).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_retire.py {plan | apply}

* ``plan`` ($0, read-only): per object its live listing under its prefix (every file, the LFS sha256 of each), its
  weights' identity against the committed record that sealed them, the LFS objects the removal frees (an object a path
  outside the prefix still names frees nothing and is kept: `relay.remove`'s rule), the account's pods.
* ``apply`` (no pod on the account: a permanent LFS deletion rewrites the repository's history, which a session
  committing to it must not race): this round's retirement record and each object's tombstone FIRST (the project's
  ledger, `logs/maintenance/inventories/checkpoint_tombstones.json`), then `relay.remove` of the whole prefix (paths
  deleted, LFS objects permanently deleted), the listing read back, the relay's live headroom re-read. Rerunnable: an
  object already absent with its tombstone is settled, never removed twice.

Only the weights' bytes go. Every structure, config, lineage, selection, hash, training log, generation, score,
analysis, conclusion, budget and authorization record stays; each object's identity stays in its tombstone.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

RECORD = C.LOGS / "storage" / "retirement_round2_capacity.json"
TOMBSTONES = REPO / "logs/maintenance/inventories/checkpoint_tombstones.json"
SCHEMA = "aadistill.stage1.multi_operator_initialization.retirement/v2"
MAIN = "AlphaAvatar/aadistill-artifacts"
TRANSPORT = "AlphaAvatar/aadistill-transport"
GIB = 2 ** 30
DECISION = ("maintainer brief 2026-12-31 (UTC, third): 「对于当前存储缺口，可以主动退役一些已经过时、被新实验淘汰、没有后续"
            "消费者的历史 checkpoint。没有必要保留所有历史模型的权重。……第一轮 MOI 混合模型已经完成科学比较，结果低于当前 "
            "Q24＋MOS baseline，第二轮也不使用它的权重。因此，我同意在确认没有后续消费者后，解除对第一轮混合模型 final 和初始化"
            "的原保留决定，直接退役这些权重，而不是迁移到开发机。……对于其他明确满足 AGENTS.md §2.5 历史 checkpoint 退役条件的"
            "对象，按照已有常设授权完成清理，不需要逐个询问。」")
LEAVES = "logs/stages/stage-1/phase_a/runs/attempt12/selected_leaf_durability.json"


def objects(root: Path = C.REPO) -> list[dict]:
    """The objects this round retires, each with the committed record that sealed its weights' sha256, its terminal
    state and its consumer audit (the facts `audit_relay_weights.py` collected on the live relay, 2026-12-31)."""
    root = Path(root)
    fin = C.read_json(root / C.rel(C.LOGS / "storage" / "finals_moi_ffn4864_q24_u28_rmos.json"))
    fe = fin["products"]["moi_ffn4864_q24_u28-s20260726/final"]
    ini = C.read_json(root / C.rel(C.INITS / "moi_ffn4864_q24_u28" / "init_record.json"))
    leaves = C.read_json(root / LEAVES)
    out = [
        {"id": "moi_r1_robust_hybrid_final", "repo": MAIN, "prefix": fe["prefix"],
         "weights": {"model.safetensors": fe["files_sha256"]["model.safetensors"]},
         "identity": C.rel(C.LOGS / "storage" / "finals_moi_ffn4864_q24_u28_rmos.json"),
         "name": "MOI round 1's robust hybrid final (moi_ffn4864_q24_u28-s20260726, lambda 7.2, fp32)",
         "experiment": "multi_operator_initialization (round 1)",
         "terminal": "round 1 CLOSED 2026-12-30; moi_robust_train closed; its registered comparison done (below Q24 + "
                     "MOS in thinking mode, ROBUST_RESULT.md)",
         "consumers": "none: no launcher, registry row or code reader names it (audit_relay_weights, 2026-12-31); "
                      "round 2 never reads its weights; the ~2B references are result records, not weights",
         "retention_record": C.rel(C.LOGS / "storage" / "finals_moi_ffn4864_q24_u28_rmos.json"),
         "retention_product": "moi_ffn4864_q24_u28-s20260726/final"},
        {"id": "moi_r1_hybrid_init", "repo": MAIN, "prefix": ini["relay"]["init"]["prefix"],
         "weights": {"init/model.safetensors": ini["checkpoint"]["files_sha256"]["model.safetensors"]},
         "identity": C.rel(C.INITS / "moi_ffn4864_q24_u28" / "init_record.json"),
         "name": "MOI round 1's hybrid untrained init (moi_ffn4864_q24_u28, bf16)",
         "experiment": "multi_operator_initialization (round 1)",
         "terminal": "round 1 CLOSED 2026-12-30; every kind that read it (moi_prep, moi_train, moi_recal, "
                     "moi_robust_train) closed",
         "consumers": "none: no launcher, registry row or code reader (audit_relay_weights, 2026-12-31); round 2 slices "
                      "FAA's Q24 init, never this one"}]
    for pre, sha in (("permanent_controls/preflight_ctl_r0860k_sa", "573847a730c1a4997a2fa4554ac2fe45d72633b1d8f3234c6ca72aac2ec4468f"),
                     ("permanent_controls/preflight_ctl_r0860k_sb", "4c6adcf8618716902d763c00a1e64db1d9a6fdcb77472d3f8a0fd5ff157a7629")):
        out.append({"id": pre.rsplit("/", 1)[-1], "repo": MAIN, "prefix": pre, "weights": {"model/model.safetensors": sha},
                    "identity": "logs/shared/validations/micro-preflight/runs/autoinit_preflight_run4/preflight_evidence.json",
                    "name": f"the autoinit micro-preflight's control {pre.rsplit('_', 1)[-1]} (Qwen3-0.6B era)",
                    "experiment": "recovery_continuation / autoinit micro-preflight",
                    "terminal": "recovery_continuation complete; the autoinit 0.6B line closed (C2 CLOSED 2026-09-24, "
                                "D-series CLOSED 2026-10-17); its local copies retired 2026-11-17 as TIER_4_DISPOSABLE",
                    "consumers": "superseded: only the completed recovery_continuation's launcher declares it "
                                 "(autoinit_continuation_launch); no open or proposed study, no registry protection"})
    for lid, sha in leaf_objects(leaves):
        out.append({"id": f"phase_a_attempt12_leaf_{lid[:12]}", "repo": TRANSPORT,
                    "prefix": f"phase_a_attempt12/selected_leaves/{lid}", "weights": {"model.safetensors": sha},
                    "identity": LEAVES, "name": f"Phase A attempt 12's selected leaf {lid} (Qwen3-0.6B era)",
                    "experiment": "phase_a (autoinit)",
                    "terminal": "phase_a complete; everything downstream of its leaves closed (Phase B, C1, C2 CLOSED "
                                "2026-09-24 with further spend not authorized, continuations complete, D-series "
                                "CLOSED); its dev-box copies retired 2026-11-09 behind tombstones",
                    "consumers": "none current: the scripts naming the transport repo are the closed experiments' own "
                                 "historical entry points (publisher, continuation_b, recovery_continuation, phase_d2); "
                                 "no test reads the repository; the autoinit line's incumbent B is a Phase B leaf whose "
                                 "weights were already retired"})
    return out


def leaf_objects(doc: dict) -> list[tuple[str, str]]:
    """``(leaf id, weights sha256)`` of attempt 12's five selected leaves, from its durability record."""
    out = []
    for r in doc["leaves"]:
        shards = [s for s in r["identity"]["shards"] if s["filename"] == "model.safetensors"]
        if len(shards) != 1:
            raise C.MOIError(f"leaf {r.get('state_id')}: not one model.safetensors shard in its identity")
        out.append((str(r["state_id"]), str(shards[0]["sha256"])))
    if len(out) != int(doc["n_leaves"]):
        raise C.MOIError(f"{len(out)} leaves read, the record names {doc['n_leaves']}")
    return sorted(out)


def listing(repo: str, prefix: str) -> dict:
    """``{path: {"oid", "size"}}`` of every file under ``prefix`` (live)."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    try:
        return {f.path: {"oid": getattr(getattr(f, "lfs", None), "sha256", None), "size": int(f.size)}
                for f in HfApi().list_repo_tree(repo, path_in_repo=prefix, recursive=True, repo_type="model")
                if hasattr(f, "size")}
    except EntryNotFoundError:
        return {}


def tree(repo: str) -> dict:
    from huggingface_hub import HfApi
    return {f.path: {"oid": getattr(getattr(f, "lfs", None), "sha256", None), "size": int(f.size)}
            for f in HfApi().list_repo_tree(repo, recursive=True, repo_type="model") if hasattr(f, "size")}


def plan(root: Path = C.REPO, *, trees: dict | None = None) -> dict:
    """Read-only: each object's live state, identity and what removing its prefix frees (module docstring)."""
    from stages.multi_operator_initialization import quote as Q
    trees = trees or {}
    rows, total = [], 0
    for o in objects(root):
        t = trees.get(o["repo"]) if o["repo"] in trees else trees.setdefault(o["repo"], tree(o["repo"]))
        here = {p: v for p, v in t.items() if p == o["prefix"] or p.startswith(o["prefix"] + "/")}
        bad = [f"{o['prefix']}/{k}: the relay holds {(here.get(o['prefix'] + '/' + k) or {}).get('oid')}, the record "
               f"{v}" for k, v in o["weights"].items() if (here.get(f"{o['prefix']}/{k}") or {}).get("oid") != v]
        rel = Q.release_of(t, [o["prefix"]])
        rows.append({**{k: o[k] for k in ("id", "repo", "prefix", "name", "weights", "identity")},
                     "present": bool(here), "paths": len(here), "identity_problems": bad if here else [],
                     "freed_bytes": rel["freed_bytes"], "shared_objects_kept": rel["shared_objects_kept"]})
        total += rel["freed_bytes"]
    return {"objects": rows, "freed_bytes": total, "freed_gib": round(total / GIB, 3)}


def reason(o: dict) -> str:
    """Why the bytes went (the tombstone's ``reason_physical_weights_deleted``): the standing rule, the object's
    terminal state and consumer audit, and the room it made."""
    return (f"AGENTS.md 2.5 standing retirement for MOI round 2's three concurrent trainings (maintainer brief "
            f"2026-12-31, third): terminal ({o['terminal']}); consumers: {o['consumers']}; its evidence and hashes are "
            "durable in its identity record; its relay room goes to the round's relay allocator")


def tombstone(o: dict, row: dict, files: dict) -> dict:
    size = sum(v["size"] for v in files.values())
    return {"canonical_id": f"relay_moi_r2_capacity_{o['id']}", "historical_paths": sorted(files),
            "store": "relay" if o["repo"] == MAIN else "transport", "relay_path": o["prefix"], "relay_repo": o["repo"],
            "retention_tier": "SUPERSEDED_HISTORICAL_WEIGHTS", "experiment": o["experiment"],
            "scientific_role": o["name"], "weights_sha256": next(iter(o["weights"].values())),
            "size_bytes": size, "size_human": f"{size / GIB:.3f} GiB", "n_files": len(files),
            "members": [{"path": p, "lfs_sha256": v["oid"], "bytes": v["size"]} for p, v in sorted(files.items())],
            "deletion_criterion": "agents_2_5_standing_retirement",
            "deletion_criterion_meaning": "a terminal historical checkpoint whose evidence and hashes are durable and that "
                                          "no consumer or anchor needs (AGENTS.md 2.5)",
            "terminal": o["terminal"], "consumers": o["consumers"], "identity_record": o["identity"],
            "reason_physical_weights_deleted": reason(o),
            "reconstruction": "retrain from the recorded recipe (new weights, not these bytes)",
            "reconstruction_kind": "retrain", "byte_identical": "not_expected",
            "maintainer_decision": DECISION, "tombstone_written_utc": C.utc(), "deleted_utc": None}


def apply(root: Path = C.REPO) -> dict:
    """Module docstring: no pod; record and tombstones first; then each removal, read back; idempotent."""
    from shared import study_engineering as SE
    from stages.depth_merge import storage as STO
    from stages.single_operator_budget import launch as L
    from stages.teacher_parent_initialization import relay as R
    pos = SE.live_position(Path(root))
    if pos.get("account_pods"):
        raise C.MOIError(f"{len(pos['account_pods'])} pod(s) exist: a permanent deletion must not race a session")
    before = STO.live()
    rec_p = Path(root) / C.rel(RECORD)
    doc = C.read_json(rec_p) if rec_p.is_file() else {
        "schema": SCHEMA, "decision": DECISION, "created_utc": C.utc(), "objects": {},
        "procedure": "identity on the live listing against the sealing record -> this record and the tombstone -> "
                     "relay.remove (whole prefix: paths deleted, LFS objects no kept path names permanently deleted) "
                     "-> the listing read back -> the relay's live headroom re-read",
        "kept": ["Q24 + MOS (the ~2B baseline) and its evidence", "FAA's untrained Q24 init (moved to the dev box, "
                 "place only)", "W24, W16, D24's adopted inits", "every structure, config, lineage, selection, hash, "
                 "log, generation, score, analysis, conclusion, budget and authorization record"],
        "authorizes": "nothing"}
    doc["headroom_before"] = {k: before[k] for k in ("headroom_gib", "used_gib", "utc")}
    trees: dict = {}
    for o in objects(root):
        t = trees.setdefault(o["repo"], tree(o["repo"]))
        files = {p: v for p, v in t.items() if p == o["prefix"] or p.startswith(o["prefix"] + "/")}
        tid = f"relay_moi_r2_capacity_{o['id']}"
        ent = doc["objects"].setdefault(o["id"], {"prefix": o["prefix"], "repo": o["repo"], "tombstone": tid})
        led = json.loads(TOMBSTONES.read_text())
        prior = next((x for x in led["tombstones"] if x["canonical_id"] == tid), None)
        if not files:
            if prior is None:
                raise C.MOIError(f"{o['prefix']}: absent and no tombstone records it: reported, never guessed")
            ent["state"] = "RETIRED"
            continue
        bad = [k for k, v in o["weights"].items() if (files.get(f"{o['prefix']}/{k}") or {}).get("oid") != v]
        if bad:
            raise C.MOIError(f"{o['prefix']}: the relay's {bad} are not the sealed record's bytes: nothing removed")
        if prior is None:
            L.write_tombstone(tombstone(o, ent, files), TOMBSTONES)       #: first: before any byte goes
        ent.update(state="TOMBSTONED", files={p: v for p, v in files.items()}, tombstone_utc=C.utc())
        C.write_json(rec_p, doc)
        rec = {"relay": o["repo"], "prefix": o["prefix"],
               "files_sha256": {p[len(o["prefix"]) + 1:]: v["oid"] for p, v in files.items() if v["oid"]}}
        #: a prefix that publishes a record (`relay.POINTER`) is removed only as THAT record (`relay.remove` protects a
        #: pointer naming other files): its weights must be the sealed bytes
        pubs = [r for r in R.records(o["prefix"], relay=o["repo"]).get("records", []) if r["record"].get("prefix") ==
                o["prefix"]] if f"{o['prefix']}/{R.POINTER}" in files else []
        if pubs:
            pf = pubs[0]["record"].get("files_sha256") or {}
            if any(pf.get(k) != v for k, v in o["weights"].items()):
                raise C.MOIError(f"{o['prefix']}: its published record names other weights than the sealed ones")
            rec["files_sha256"] = dict(pf)
        got = R.run_online("remove", {"record": rec, "whole_prefix": True,
                                      "message": f"MOI round 2 capacity: retire {o['id']} (tombstone {tid})"},
                           timeout_s=3600)
        ok = bool(got.get("verified_absent"))
        ent.update(state="RETIRED" if ok else "REMOVAL_UNVERIFIED",
                   removal={k: got.get(k) for k in ("removed_paths", "lfs_objects_deleted", "lfs_left", "paths_left",
                                                     "shared_oids_kept", "freed_bytes", "verified_absent", "error")},
                   utc=C.utc())
        led = json.loads(TOMBSTONES.read_text())
        e = next(x for x in led["tombstones"] if x["canonical_id"] == tid)
        e.update(deleted_utc=C.utc() if ok else None,
                 deletion={"status": "DELETED" if ok else "PENDING", "freed_bytes": got.get("freed_bytes"),
                           "lfs_objects_deleted": got.get("lfs_objects_deleted"),
                           "shared_oids_kept": got.get("shared_oids_kept")})
        TOMBSTONES.write_text(json.dumps(led, indent=1, ensure_ascii=False) + "\n")
        trees.pop(o["repo"], None)                      #: the next object reads the tree after this deletion
        C.write_json(rec_p, doc)
        if o.get("retention_record"):
            rp = Path(root) / o["retention_record"]
            r = C.read_json(rp)
            pe = r["products"][o["retention_product"]]
            pe.update(kept_on="retired" if ok else pe.get("kept_on"),
                      retired={"tombstone": tid, "utc": C.utc(), "decision": "maintainer brief 2026-12-31 (third)",
                               "verified_absent": ok})
            rp.write_text(json.dumps(r, indent=1) + "\n")
    after = STO.live()
    doc["headroom_after"] = {k: after[k] for k in ("headroom_gib", "used_gib", "utc")}
    doc["updated_utc"] = C.utc()
    C.write_json(rec_p, doc)
    return doc


START_RECORD = "logs/stages/stage-1/multi_operator_initialization/storage/relocation_round2_start.json"


def start_object(root: Path = C.REPO) -> dict:
    """FAA's untrained Q24 init (round 2's start), KEPT: moved to the dev box by the verified relocation tool (place
    only, every byte kept), its relay copy then retired behind its tombstone."""
    s = C.read_json(Path(root) / "configs/stages/stage-1/multi_operator_initialization/round2.json")["start"]
    return {"name": "FAA's untrained Q24 init (faa_ffn3200_q24; bf16) -- MOI round 2's start", "sealed": s["init_record"],
            "key": "relay.init", "retention": "logs/stages/stage-1/ffn_attention_allocation/storage/init_faa_ffn3200_q24.json",
            "product": "faa_ffn3200_q24/init", "store": "~/aad-artifacts/stage1_ffn_attention_allocation",
            "weights": "init/model.safetensors", "config": "init/config.json",
            "sha256_prefix": s["model_safetensors_sha256"][:8], "producer_run": "faa_build_20261223_160231",
            "experiment": "ffn_attention_allocation", "results": s["init_record"],
            "decision": ("maintainer brief 2026-12-31 (UTC, third): 「FAA Q24＋FFN3200 未训练初始化 3.780 GiB：保留，允许迁移到"
                         "开发机」"), "record": START_RECORD,
            "reason": ("relocation to the dev box (MOI round 2's relay room for the three-pod parallel training): the "
                       "start is KEPT on the dev box, verified file by file and structurally; the relay copy is redundant"),
            "expected": {"n_parameters": int(s["num_parameters"]), "dtype": "BF16", "num_hidden_layers": 36},
            "tombstone_prefix": "relay_moi_r2_start_faa_q24_init"}


def move_start(cmd: str, root: Path = C.REPO) -> dict:
    """``plan`` / ``fetch`` / ``retire`` of the start (`start_object`); ``retire`` resumable (`round2_relocate.
    settle_object` first; only a copy the relay still lists is removed)."""
    from stages.multi_operator_initialization import round2_relocate as RL
    t, o = RL.tool(), start_object(root)
    if cmd == "plan":
        return t.plan({"faa_q24_start": o})
    if cmd == "fetch":
        return t.fetch({"faa_q24_start": o})
    st = RL.settle_object(o, root, t=t)
    if st["state"] == "RELAY_COPY_PRESENT":
        t.retire({"faa_q24_start": o})
        st = RL.settle_object(o, root, t=t)
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "apply", "start-plan", "start-fetch", "start-retire"))
    a = ap.parse_args(argv)
    if a.cmd.startswith("start-"):
        print(C.dumps(move_start(a.cmd.split("-", 1)[1])))
        return 0
    if a.cmd == "plan":
        p = plan()
        print(json.dumps(p, indent=1)[:12000])
        return 0 if all(not r["identity_problems"] for r in p["objects"]) else 1
    d = apply()
    print(json.dumps({k: d.get(k) for k in ("headroom_before", "headroom_after")} |
                     {"objects": {k: v.get("state") for k, v in d["objects"].items()}}, indent=1))
    return 0 if all(v.get("state") == "RETIRED" for v in d["objects"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
