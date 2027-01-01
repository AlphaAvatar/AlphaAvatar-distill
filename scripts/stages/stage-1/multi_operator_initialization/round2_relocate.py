#!/usr/bin/env python3
"""A numbered MOI round's finals moved to the dev box, one candidate at a time, after its training session evaluated it
in both modes (round 2: maintainer brief 2026-12-31 (UTC), section 6; a later round: its ``round<n>.json :: storage.
finals_relocation``): every weight byte kept, only the place changes. The verified relocation tool's own procedure
(`scripts/maintenance/consolidation/relocate_dms_option_a.py`: ``plan`` -> ``fetch`` -> ``retire``), the object built
from the candidate's sealed final record with the candidate's OWN round's decision, record, tombstone prefix and
reason -- never the tool's DMS defaults, never another round's ($0 GPU).

Everything is derived from the candidate's identity (its arm name names its round, `rounds.of_arm`): the training
kind its session must be, the seed and unit, the local store, the finals record, the relocation record
(``storage/relocation_round<n>_finals.json``), the tombstone prefix (``relay_moi_r<n>_final_<key>``) and the
decision; a sealed final whose prefix is not under the round's own relay prefix is refused. Round 2's record,
decision and tombstones are unchanged.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_relocate.py \\
        {plan | fetch | retire} --arm <candidate> --run-id <its COMPLETE moi_r<n>_train run>

* ``plan`` ($0, read-only): the tool's dry run (the sealed manifest, the relay's LFS sha256 of every path, the dev box's
  room against its reserve) and this round's release check (`release_problems`).
* ``fetch``: the final downloaded in full, every file re-hashed on the dev box's disk, the safetensors header and a
  tensor read back, the structure checked against the candidate's parameter count, fp32 and 36 logical positions; its
  finals record (``logs/.../storage/finals_<arm>.json``) becomes a dev-box entry with ``relocated``.
* ``retire`` (no pod on the account; after ``fetch``): `release_problems` again on the live listing; the local copy
  re-hashed, the tombstone FIRST, the relay copy removed, confirmed absent, the local copy re-hashed once more.

Both run only after the candidate's session is closed out COMPLETE (its final verified on the relay and evaluated in
both modes against THAT final: `depth_merge.session.completion`) -- the evaluation and the analysis read the result
records, and any later reader of the weights resolves them through the finals record (`finals_entry`).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

#: round 2's relocation record, decision and reason (kept byte for byte: its finals records and tombstones cite them)
RECORD = "logs/stages/stage-1/multi_operator_initialization/storage/relocation_round2_finals.json"
DECISION = ("maintainer brief 2026-12-31 (UTC), section 6: 「后续每个候选完成训练及评测后，优先将正式 final 迁移到开发机，"
            "重新核对完整文件哈希、模型身份及可用性，再删除已核验迁移的 relay 副本。更新存储登记、finals 记录及相关消费者，"
            "保证后续评测、分析和实验复用能够正确找到迁移后的模型。」")
REASON = ("relocation to the dev box (MOI round 2, maintainer brief 2026-12-31): the candidate's final, trained and "
          "evaluated in both modes, is kept on the dev box, verified file by file and structurally, and registered; the "
          "relay copy is redundant and its room is the next candidate's save-point rotation")


def tool():
    spec = importlib.util.spec_from_file_location(
        "relocate_dms_option_a", REPO / "scripts/maintenance/consolidation/relocate_dms_option_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _round(arm: str):
    from stages.multi_operator_initialization import rounds as R
    return R.of_arm(arm)


def terms(arm: str, root: Path = C.REPO) -> dict:
    """The relocation terms of ``arm``'s round: round 2's constants; a later round's registered decision and reason
    (``round<n>.json :: storage.finals_relocation``, both required) and its own record."""
    from stages.multi_operator_initialization import round2_structure as R2S
    rnd = _round(arm)
    if rnd.n == 2:
        return {"record": RECORD, "decision": DECISION, "reason": REASON}
    fr = (R2S.round2(root, rnd).get("storage") or {}).get("finals_relocation") or {}
    miss = [k for k in ("decision", "reason") if not fr.get(k)]
    if miss:
        raise C.MOIError(f"round {rnd.n} registers no finals relocation {miss} (round{rnd.n}.json :: storage."
                         "finals_relocation): nothing of its finals is moved under another round's decision")
    return {"record": f"{C.rel(C.LOGS)}/storage/relocation_round{rnd.n}_finals.json", "decision": fr["decision"],
            "reason": fr["reason"]}


def unit(arm: str, root: Path = C.REPO) -> str:
    """The candidate's training unit (``<arm>-s<seed>``), the seed its OWN round registers."""
    from stages.multi_operator_initialization import round2_structure as R2S
    return f"{arm}-s{int(R2S.round2(root, _round(arm))['training']['seed'])}"


def sealed_path(arm: str, run_id: str, root: Path = C.REPO) -> str:
    return f"{C.rel(C.LOGS)}/runs/{run_id}/evidence/{unit(arm, root)}/final.json"


def prefix_root(arm: str, root: Path = C.REPO) -> str:
    """Where the candidate's round keeps its units on the relay (``<relay_prefix_root>/<arm>/``)."""
    from stages.multi_operator_initialization import round2_structure as R2S
    return f"{R2S.round2(root, _round(arm))['storage']['relay_prefix_root']}/{arm}/"


def session_problems(arm: str, run_id: str, root: Path = C.REPO) -> list[str]:
    """The candidate's training session closed out COMPLETE for THIS arm (`depth_merge.session.completion`: its final
    verified at its placement, its sets in both modes complete against it) and its sealed final record committed."""
    kind = _round(arm).kinds["train"]
    p = Path(root) / C.rel(C.LOGS) / "runs" / run_id / "closeout" / "session_completion.json"
    if not p.is_file():
        return [f"{run_id} has no closeout session_completion.json"]
    doc = C.read_json(p)
    bad = []
    if doc.get("kind") != kind or doc.get("arm") != arm or doc.get("status") != "COMPLETE":
        bad.append(f"{run_id} is a {doc.get('kind')!r} session of {doc.get('arm')!r} closed {doc.get('status')!r}, not "
                   f"a COMPLETE {kind} session of {arm} (trained and evaluated in both modes)")
    sp = Path(root) / sealed_path(arm, run_id, root)
    if not sp.is_file():
        bad.append(f"no sealed final record {sealed_path(arm, run_id, root)}")
    elif not str(C.read_json(sp).get("prefix") or "").startswith(prefix_root(arm, root)):
        bad.append(f"the sealed final's prefix {C.read_json(sp).get('prefix')!r} is not under its round's "
                   f"{prefix_root(arm, root)}")
    return bad


def release_problems(arm: str, run_id: str, tree: dict | None = None, root: Path = C.REPO) -> list[str]:
    """`session_problems`, and the final's relay release as the live listing states it: its LFS objects referenced by
    no path outside its prefix, the bytes freed equal to its listed LFS bytes (`quote.release_of`)."""
    from stages.multi_operator_initialization import quote as Q
    bad = session_problems(arm, run_id, root)
    if bad:
        return bad
    prefix = C.read_json(Path(root) / sealed_path(arm, run_id, root))["prefix"]
    tree = tree if tree is not None else Q.relay_tree()
    r = Q.release_of(tree, [prefix])
    if r["paths"] == 0:
        bad.append(f"{prefix}: nothing listed on the relay")
    if r["shared_objects_kept"]:
        bad.append(f"{prefix}: LFS objects shared with paths that stay: {r['shared_objects_kept']}")
    if r["freed_bytes"] != r["listed_bytes"] - r["non_lfs_bytes"]:
        bad.append(f"{prefix}: frees {r['freed_bytes']} of its {r['listed_bytes'] - r['non_lfs_bytes']} LFS bytes")
    return bad


def obj(arm: str, run_id: str, root: Path = C.REPO) -> dict:
    """The tool's object for ``arm``'s final (`relocate_dms_option_a`'s fields), from its sealed final record."""
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_structure as R2S
    rnd = _round(arm)
    a = R2.arm_entry(arm, root)
    tm = terms(arm, root)
    rec = C.read_json(Path(root) / sealed_path(arm, run_id, root))
    w = rec["files_sha256"]["model.safetensors"]
    return {"name": f"MOI round {rnd.n} {a['key'].upper()} final ({unit(arm, root)}; fp32)",
            "sealed": sealed_path(arm, run_id, root),
            "key": None, "retention": C.rel(R2.finals_path(arm)), "product": f"{unit(arm, root)}/final",
            "store": R2S.round2(root, rnd)["storage"]["local_store"], "weights": "model.safetensors",
            "config": "config.json", "sha256_prefix": w[:8], "producer_run": run_id,
            "experiment": f"multi_operator_initialization (round {rnd.n})",
            "results": f"{C.rel(C.LOGS)}/runs/{run_id}/closeout/session_completion.json",
            "decision": tm["decision"], "record": tm["record"], "reason": tm["reason"],
            "expected": {"n_parameters": int(a["final"]["num_parameters"]), "dtype": "F32",
                         "num_hidden_layers": int(a["geometry"]["num_hidden_layers"])},
            "tombstone_prefix": f"relay_{rnd.label}_final_{a['key']}",
            "fetch_problems": (lambda: session_problems(arm, run_id, root)),
            "retire_problems": (lambda: release_problems(arm, run_id, root=root))}


def tombstone_id(o: dict, files: dict) -> str:
    """The tombstone id the tool writes for ``o`` (`relocate_dms_option_a.retire`)."""
    return f"{o['tombstone_prefix']}_{files[o['weights']][:16]}"


def settle(arm: str, run_id: str, root: Path = C.REPO, *, t=None, relay_state: dict | None = None) -> dict:
    """`settle_object` for ``arm``'s final (its training session ``run_id``)."""
    return settle_object(obj(arm, run_id, root), root, t=t, relay_state=relay_state)


def settle_object(o: dict, root: Path = C.REPO, *, t=None, relay_state: dict | None = None) -> dict:
    """The relocation's state re-established from what exists, idempotently -- the dev box's copy re-hashed against
    the sealed manifest, the finals record, the tombstone, the LIVE relay listing of the object's paths -- and, when
    an earlier ``retire`` removed the relay copy but stopped before writing its records, those records completed:

    * ``RETIRED``: the finals record already says so; nothing changes.
    * ``NOT_FETCHED``: no verified dev-box entry; ``fetch`` comes first (the tool's own fetch is idempotent).
    * ``RELAY_COPY_PRESENT``: the relay still lists the object's paths; ``retire`` removes them (tombstone first).
    * ``SETTLED``: the relay lists none of them, the tombstone for exactly these bytes exists and the dev box's copy
      re-hashes to the manifest: the removal happened -- the tombstone's deletion and the finals record are written
      as DELETED / retired (``settled``), with the evidence read.
    * refused (``MOIError``): the dev box's copy does not re-hash, or the relay copy is gone with no tombstone of
      these bytes -- reported, never guessed."""
    t = t or tool()
    arm = o["product"]
    rec, files = t.manifest(o)
    ret = t._retention(o)
    entry = (ret.get("products") or {}).get(o["product"]) or {}
    rc = (entry.get("relocated") or {}).get("relay_copy") or {}
    if isinstance(rc, dict) and rc.get("retired"):
        return {"state": "RETIRED", "tombstone": rc.get("tombstone")}
    if entry.get("kept_on") != "dev_box" or not (entry.get("readable") or {}).get("ok"):
        return {"state": "NOT_FETCHED"}
    here = {k: C.sha256_file(Path(entry["path"]) / k) for k in files}
    if here != files:
        raise C.MOIError(f"{arm}: the dev box's copy does not re-hash to the sealed manifest; nothing is settled")
    live = relay_state if relay_state is not None else t.relay_check(rec, files)
    if int(live.get("present") or 0) > 0:
        return {"state": "RELAY_COPY_PRESENT", "relay": live}
    tid = tombstone_id(o, files)
    tdoc = C.read_json(t.TOMBSTONES)
    tomb = next((x for x in tdoc["tombstones"] if x.get("canonical_id") == tid), None)
    members = [{"path": f"{rec['prefix']}/{k}", "sha256": v} for k, v in sorted(files.items())]
    if tomb is None or tomb.get("members") != members:
        raise C.MOIError(f"{arm}: the relay lists none of {rec['prefix']}'s paths and no tombstone {tid} records these "
                         "bytes: reported, never guessed")
    now = C.utc()
    if (tomb.get("deletion") or {}).get("status") != "DELETED":
        att = [*((tomb.get("deletion") or {}).get("attempts") or []),
               {"utc": now, "verified_absent": True, "relay_paths_present_after": 0, "by": "settle (live listing)"}]
        tomb.update(deleted_utc=tomb.get("deleted_utc") or now,
                    deletion={**(tomb.get("deletion") or {}), "status": "DELETED", "attempts": att})
        t.TOMBSTONES.write_text(__import__("json").dumps(tdoc, indent=1, ensure_ascii=False) + "\n")
    entry.setdefault("relocated", {})["relay_copy"] = {
        "retired": True, "tombstone": tid, "utc": now,
        "settled": {"rule": "the relay listed none of the object's paths, the tombstone of these bytes existed and "
                            "the dev box's copy re-hashed to the sealed manifest", "relay": live, "local_sha256": here}}
    ret["checked_utc"] = now
    rp = Path(root) / o["retention"]
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(__import__("json").dumps(ret, indent=1) + "\n")
    log_p = Path(root) / o.get("record", RECORD)
    log = C.read_json(log_p) if log_p.is_file() else {"schema": "aadistill.stage1.multi_operator_initialization."
                                                               "round2_relocation/v1",
                                                     "decision": o.get("decision", DECISION), "objects": {}}
    log.setdefault("objects", {}).setdefault(arm, {})["settled"] = {"utc": now, "tombstone": tid, "relay": live}
    C.write_json(log_p, log)
    return {"state": "SETTLED", "tombstone": tid}


def R2_finals_path(arm: str) -> Path:
    from stages.multi_operator_initialization import round2 as R2
    return R2.finals_path(arm)


def finals_entry(arm: str, root: Path = C.REPO) -> dict:
    """Where ``arm``'s final is kept now, as its finals record says (the one place a reader resolves it): ``kept_on``
    (relay or dev box), the dev-box path or the relay prefix, and the files' sha256."""
    from stages.multi_operator_initialization import round2 as R2
    p = Path(root) / C.rel(R2.finals_path(arm))
    if not p.is_file():
        raise C.MOIError(f"{arm}: no finals record {C.rel(R2.finals_path(arm))} (not trained)")
    doc = C.read_json(p)
    e = (doc.get("products") or {}).get(f"{unit(arm, root)}/final")
    if not e:
        raise C.MOIError(f"{arm}: the finals record holds no {unit(arm, root)}/final")
    return e


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "fetch", "retire"))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    bad = session_problems(a.arm, a.run_id)
    if bad:
        print("REFUSED: " + "; ".join(bad))
        return 1
    t, objs = tool(), {a.arm: obj(a.arm, a.run_id)}
    if a.cmd == "plan":
        doc = t.plan({k: {**o, "retire_problems": None} for k, o in objs.items()})
        doc["release_problems"] = {a.arm: release_problems(a.arm, a.run_id)}
        print(C.dumps(doc))
        return 0 if not doc["release_problems"][a.arm] and doc["fits"] else 1
    if a.cmd == "fetch":
        print(C.dumps(t.fetch(objs)))
        return 0
    #: retire is resumable: the state is re-established first (`settle`); only a copy the relay still lists is removed
    st = settle(a.arm, a.run_id, t=t)
    if st["state"] == "RELAY_COPY_PRESENT":
        t.retire(objs)
        st = settle(a.arm, a.run_id, t=t)
    print(C.dumps(st))
    return 0 if st["state"] in ("RETIRED", "SETTLED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
