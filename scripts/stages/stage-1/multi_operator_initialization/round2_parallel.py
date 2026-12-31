#!/usr/bin/env python3
"""MOI round 2's parallel-training storage audit ($0, read-only): can W24, W16 and D24 train at once on three
independent single-L40S pods without paid storage, keeping every candidate's full recovery (maintainer brief
2026-12-31, second, section 4)?

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_parallel.py [--write]

* **What is on the relay** (the live tree, every LFS object once): each prefix classified -- ``training_input`` (a
  pod of this round reads it: the three inits, the setup wheelhouses, the A-MIX pack, the session bundles),
  ``moi_kept`` (this experiment's or its start's research objects the maintainer KEPT: relocation to the dev box is
  the existing place-only procedure, never a deletion), ``other`` (another stage's object: its consumers are not
  this round's to judge). The account's other private repository shares the same quota and is listed apart.
* **What the candidates need** (admission sizes: formula + the design's object allowance; `round2_quote`): a save
  point holds the fp32 weights and the AdamW moments (4P + 8T), a final the fp32 weights (4P).
* **Each way to hold them at once, its WORST-CASE peak** (never the typical one):

  1. ``independent``: each session its own two-copy rotation (`depth_merge.session.training_relay_need`, a static
     allowance its pod-local ledger enforces: `--relay-capacity-bytes`): the sum of the three needs.
  2. ``serialized_swaps``: one global allocator lets at most ONE candidate hold its second save point at a time (the
     new copy verified before the old one goes): every candidate's save point + the largest one + one margin + the
     closeout archives. Needs a cross-pod allocator: the existing ledger lives on one pod's filesystem
     (`shared.pod.parallel_units`).
  3. ``first_save_point_only``: no rotation once all three hold a save point -- safe in bytes but each candidate's
     recovery point stays at its first save point (up to ~8,600 steps old): NOT full recovery.

* **Capacity**: the relay's live headroom, and what relocating ``moi_kept`` objects would add -- bounded by the dev
  box's live free space less the relocation tool's reserve and the three sessions' evidence bounds (the dev box is
  shared with another project's work: its free space is not ours to promise).

The verdict per way: fits / the gap in GiB. Nothing is moved, deleted, uploaded or bought here.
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

OUT = C.RESULTS / "moi_round2_parallel_storage.json"
SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_parallel_storage/v1"
GIB = 2 ** 30
TRANSPORT = "AlphaAvatar/aadistill-transport"
#: prefixes a round-2 training pod reads (setup, its init, its pack, its code bundle)
TRAINING_INPUTS = ("durable/stage1_multi_operator_initialization_r2/", "transfer/wheelhouse_", "transfer/stage3_sr/",
                   "transfer/aad_autoinit_")
#: this experiment's and its start's objects the maintainer kept (round 1's robust final and init, FAA's untrained Q24
#: init = round 2's start): relocatable to the dev box by the existing verified procedure (place only)
MOI_KEPT = ("durable/stage1_multi_operator_initialization_rmos/", "durable/stage1_multi_operator_initialization/",
            "durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/")


def classify(path: str) -> str:
    if path.startswith(TRAINING_INPUTS):
        return "training_input"
    if path.startswith(MOI_KEPT):
        return "moi_kept"
    return "other"


def relay_holdings(tree: dict) -> dict:
    """Bytes per class and per top prefix, every LFS object counted once: ``training_input`` if any path a pod reads
    names it, ``moi_kept`` only if EVERY path naming it is one (relocating the others' paths would free nothing),
    else ``other``."""
    paths_of: dict = {}
    for p, v in tree.items():
        paths_of.setdefault(v["oid"] or f"git:{p}", []).append(p)
    cls, top = {}, {}
    for key, ps in sorted(paths_of.items()):
        kinds = {classify(p) for p in ps}
        c = "training_input" if "training_input" in kinds else "moi_kept" if kinds == {"moi_kept"} else "other"
        p = sorted(ps)[0]
        v = tree[p]
        cls[c] = cls.get(c, 0) + int(v["size"])
        parts = p.split("/")
        k = "/".join(parts[:3]) if parts[0] == "durable" else "/".join(parts[:2])
        top.setdefault(c, {}).setdefault(k, 0)
        top[c][k] += int(v["size"])
    return {"bytes_by_class": cls, "prefixes_by_class": {c: dict(sorted(d.items(), key=lambda kv: -kv[1]))
                                                         for c, d in top.items()}}


def needs(root: Path = C.REPO) -> dict:
    """Per candidate its save point and final at their admission sizes, its session's own relay need, and the
    design's margin and closeout-archive bound."""
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_quote as Q
    out = {}
    for arm in R2.arm_names(root):
        d = C.read_json(Path(root) / C.rel(R2.design_path(arm)))
        allow = int(d["storage"]["object_allowance"]["bytes"])
        b = R2.arms(root)[arm]["final"]["checkpoint_bytes"]
        out[arm] = {"save_point": int(b["save_point"]) + allow, "final": int(b["final_fp32"]) + allow,
                    "session_need": int(Q.arm_relay_need(arm, root)["need_bytes"]),
                    "margin": int(float(d["storage"]["relay_margin_gib"]) * GIB),
                    "archive": int(d["storage"]["closeout_archive_bytes_bound"])}
    return out


def ways(n: dict) -> dict:
    """The worst-case peak of each way (module docstring)."""
    sp = [v["save_point"] for v in n.values()]
    fin = [v["final"] for v in n.values()]
    margin = max(v["margin"] for v in n.values())
    archives = sum(v["archive"] for v in n.values())
    #: the end of a candidate: its final put beside its last save point; the others still hold theirs (and, with a
    #: swap slot, one of them may be mid-swap): bounded by the swap peak below, since a final is smaller than a save point
    return {
        "independent": {"peak_bytes": sum(v["session_need"] for v in n.values()), "full_recovery": True,
                        "needs": "nothing new: each pod-local ledger enforces its own static allowance"},
        "serialized_swaps": {"peak_bytes": sum(sp) + max(sp) + margin + archives, "full_recovery": True,
                             "needs": "a NEW cross-pod allocator (the existing ledger is pod-local): at most one "
                                      "candidate's second save point at a time"},
        "allocated": {"peak_bytes": sum(sp) + max(sp) + margin + archives + RETRY_BUNDLES_BYTES,
                      "full_recovery": True,
                      "needs": "the cross-pod allocator (shared.pod.relay_allocator): every pod's ledger admits every "
                               "upload (save point, final, retry) within its limit; one slot for any second object; "
                               "the peak is the allocator's capacity under any interleaving"},
        "first_save_point_only": {"peak_bytes": sum(sp) + max(max(fin), 0) + margin + archives,
                                  "full_recovery": False,
                                  "needs": "a cross-pod allocator; each candidate's recovery point stays at its first "
                                           "save point while all three hold one"}}


#: what the allocator keeps out of its capacity beside the members' limits: one margin, each candidate's closeout
#: archive bound (a resume archive the dev box stages) and its retry bundles (a code bundle per later attempt)
MARGIN_BYTES = GIB
RETRY_BUNDLES_BYTES = 3 * 100 * 10 ** 6


def allocator_terms(root: Path = C.REPO) -> dict:
    """The allocator's members and slot from the candidates' sizes (`needs`): each base one save point at its
    admission size, the slot the largest; the static reserve the archives and retry bundles."""
    n = needs(root)
    bases = {a: v["save_point"] for a, v in n.items()}
    return {"bases": bases, "slot_bytes": max(bases.values()),
            "static_reserved_bytes": sum(v["archive"] for v in n.values()) + RETRY_BUNDLES_BYTES,
            "margin_bytes": MARGIN_BYTES,
            "need_bytes": sum(bases.values()) + max(bases.values()) + sum(v["archive"] for v in n.values())
            + RETRY_BUNDLES_BYTES + MARGIN_BYTES}


def allocator_create(root: Path = C.REPO, *, relay_live: dict | None = None) -> dict:
    """The round's allocator (refused if it exists, if any pod exists, or if the live headroom does not hold every
    base, the slot, the reserve and the margin)."""
    from shared import study_engineering as SE
    from shared.pod import relay_allocator as RA
    from stages.depth_merge import storage as STO
    from stages.multi_operator_initialization import launch as L
    pos = SE.live_position(Path(root))
    if pos.get("account_pods"):
        raise C.MOIError("pods exist: the allocator's capacity is measured before any session of the round adds bytes")
    live = relay_live or STO.live()
    t = allocator_terms(root)
    cap = int(live["headroom_bytes"]) - t["margin_bytes"]
    doc = RA.create(L.r2_allocator_path(), capacity_bytes=cap, slot_bytes=t["slot_bytes"],
                    static_reserved_bytes=t["static_reserved_bytes"], bases=t["bases"],
                    basis={"relay_live": {k: live[k] for k in ("headroom_bytes", "headroom_gib", "used_gib", "utc")},
                           "margin_bytes": t["margin_bytes"], "need_bytes": t["need_bytes"],
                           "rule": "capacity = the live headroom less one margin; every candidate's base (its "
                                   "save point at its admission size), the slot (the largest save point), the "
                                   "archives and the retry bundles must fit it"})
    allocator_record(root)
    return doc


def allocator_record(root: Path = C.REPO) -> Path:
    """The allocator's state and its decision log copied into the experiment's storage records (the live file is on
    the dev box beside the round's store): at its creation, and again at the round's end."""
    from shared.pod import relay_allocator as RA
    from stages.multi_operator_initialization import launch as L
    path = L.r2_allocator_path()
    lg = Path(str(path) + ".log.jsonl")
    rows = [json.loads(x) for x in lg.read_text().splitlines() if x.strip()] if lg.is_file() else []
    dest = Path(root) / C.rel(C.LOGS) / "storage" / "relay_allocator_round2.json"
    C.write_json(dest, {"schema": "aadistill.stage1.multi_operator_initialization.relay_allocator_record/v1",
                        "recorded_utc": C.utc(), "live_path": str(path), "state": RA.load(path),
                        "log_rows": len(rows), "log": rows,
                        "reading": "the cross-pod relay allocator of MOI round 2's three concurrent trainings "
                                   "(shared.pod.relay_allocator; maintainer brief 2026-12-31, third)"})
    return dest


#: a wait for room longer than this is logged every round (the slot's typical hold is minutes; its floor-rate worst
#: case `launch.r2_final_room_wait_s`)
STALE_WAIT_S = 1800.0


def coordinate_round(root: Path = C.REPO) -> dict:
    """One allocator round over the candidates whose session is live (its pod's ssh endpoint in its launch log, no
    closeout yet): their pods' ledgers read and set (`relay_allocator.round_once`); a session closed out leaves it."""
    import re
    import time
    from aadistill.infrastructure.remote import SSHTarget
    from shared import study_engineering as SE
    from shared.pod import relay_allocator as RA
    from stages.depth_merge import concurrent_sessions as CC
    from stages.multi_operator_initialization import launch as L
    path = L.r2_allocator_path()
    doc = RA.load(path)
    controls, ended = {}, []
    for arm, m in doc["members"].items():
        act = m.get("active") or {}
        run = m.get("active_run")
        if not run:
            if doc.get("slot_holder") == arm and m.get("runs"):
                ended.append((arm, m["runs"][-1]))       #: ended still holding the slot: read again each round
            continue
        if CC.ended(Path(root) / C.rel(C.LOGS) / "runs" / run)[0]:
            ended.append((arm, run))
            continue
        lg = Path(act.get("scr") or "") / "launch.log"
        #: the runner's log carries the pod's raw output (not always UTF-8): read it as bytes replaced
        hits = re.findall(r"TCP 22 at ([0-9.]+):(\d+)", lg.read_text(errors="replace")) if lg.is_file() else []
        if not hits:
            continue
        host, port = hits[-1]
        launch = L.launch_spec(L.R2TRAIN, arm=arm)
        ev = Path(SE.evidence_dir(launch, run))
        ledger = str(ev.parent / f"relay_ledger_{run}.json")
        controls[arm] = RA.PodControl(SSHTarget(host, port), repo=SE.POD_REPO, python="/opt/train/bin/python",
                                      ledger=ledger, lock=ledger + ".lock")
    from stages.depth_merge import session as S
    ended_rows = []
    for arm, run in ended:
        #: the ended pod's superseded save points removed from the dev box and confirmed absent (a pod lost mid-swap
        #: leaves two), then the allocator reads what the relay holds for the candidate: its slot is released only
        #: when that is within its base
        try:
            rec = S.reclaim_arm(L.VARIANT, L.R2TRAIN, arm)
        except Exception as exc:                                 # noqa: BLE001 -- recorded; the end still reads
            rec = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        got = CC.end(L.VARIANT.concurrent[L.R2TRAIN], arm, run,
                     gone=CC.ended(Path(root) / C.rel(C.LOGS) / "runs" / run)[1])
        ended_rows.append({"arm": arm, "run_id": run, "reclaim": {k: rec.get(k) for k in ("error",) if k in rec} or
                           "done", "slot_holder": got.get("slot_holder")})
    out = RA.round_once(path, controls) if controls else {"actions": [], "limits": {}}
    out["ended"] = ended_rows
    #: recovery-point staleness: a member waiting for room longer than this is logged each round (its last durable
    #: save point is older than the trainer's)
    for arm, m in RA.load(path)["members"].items():
        since = RA._epoch(m.get("waiting_since"))
        if since is not None and time.time() - since > STALE_WAIT_S:
            RA.log(path, "waiting_long", key=arm, waiting_since=m["waiting_since"], waiting_what=m.get("waiting_what"),
                   slot_holder=RA.load(path).get("slot_holder"))
    return out


def coordinate(root: Path = C.REPO, *, every_s: float = 60.0, rounds: int | None = None) -> None:
    """`coordinate_round` every ``every_s`` until no member has an active session (or ``rounds``); each round's
    actions appended to the allocator's log; an exception is logged and the loop goes on (a pod's ledger never needs
    the coordinator to stay within its limit)."""
    import time
    from shared.pod import relay_allocator as RA
    from stages.multi_operator_initialization import launch as L
    path = L.r2_allocator_path()
    n = 0
    while rounds is None or n < rounds:
        n += 1
        try:
            got = coordinate_round(root)
            if got["actions"] or got["ended"]:
                RA.log(path, "round", actions=len(got["actions"]), ended=got["ended"], slot_holder=got.get("slot_holder"))
        except Exception as exc:                                    # noqa: BLE001 -- logged; the next round retries
            RA.log(path, "round_failed", error=f"{type(exc).__name__}: {str(exc)[:400]}")
        doc = RA.load(path)
        if rounds is None and n > 30 and not any(m.get("active_run") for m in doc["members"].values()):
            RA.log(path, "coordinator_stopped", why="no member has an active session")
            allocator_record(root)
            return
        time.sleep(every_s)


def audit(live: bool = True, root: Path = C.REPO, *, tree: dict | None = None, relay_live: dict | None = None,
          dev: dict | None = None, transport: dict | None = None) -> dict:
    from stages.multi_operator_initialization import round2_relocate as RL
    if live:
        from stages.depth_merge import storage as STO
        from stages.multi_operator_initialization import quote as Q
        tree = tree if tree is not None else Q.relay_tree()
        relay_live = relay_live or STO.live()
        dev = dev or STO.dev_box_live()
        if transport is None:
            from huggingface_hub import HfApi
            files = list(HfApi().list_lfs_files(TRANSPORT, repo_type="model"))
            transport = {"repo": TRANSPORT, "lfs_bytes": int(sum(f.size for f in files)), "objects": len(files)}
    hold = relay_holdings(tree or {})
    n = needs(root)
    w = ways(n)
    head = int(relay_live["headroom_bytes"])
    reserve = int(RL.tool().reserve_bytes())
    evidence = int(1.5 * GIB) * len(n)
    dev_free = int(dev.get("free_bytes") or dev["free_gib"] * GIB)
    movable = int(hold["bytes_by_class"].get("moi_kept", 0))
    can_take = max(0, dev_free - reserve - evidence)
    moved = min(movable, can_take)
    caps = {"relay_headroom": head, "after_relocating_moi_kept": head + moved}
    verdict = {}
    for k, v in w.items():
        verdict[k] = {"peak_gib": round(v["peak_bytes"] / GIB, 2), "full_recovery": v["full_recovery"],
                      "needs": v["needs"],
                      **{f"gap_gib_{c}": round(max(0, v["peak_bytes"] - cap) / GIB, 2) for c, cap in caps.items()},
                      "fits_now": v["peak_bytes"] <= head,
                      "fits_after_relocating_moi_kept": v["peak_bytes"] <= head + moved}
    return {"schema": SCHEMA, "computed_utc": C.utc(), "authorizes": "nothing",
            "relay_live": {k: relay_live.get(k) for k in ("relay", "headroom_gib", "used_gib", "utc")},
            "relay_holdings_gib": {c: round(b / GIB, 3) for c, b in hold["bytes_by_class"].items()},
            "relay_prefixes_gib": {c: {k: round(b / GIB, 3) for k, b in d.items()}
                                   for c, d in hold["prefixes_by_class"].items()},
            "quota_shared_with": transport,
            "dev_box_live": {k: dev.get(k) for k in ("path", "free_gib", "utc")},
            "dev_box": {"reserve_gib": round(reserve / GIB, 2), "evidence_bounds_gib": round(evidence / GIB, 2),
                        "can_take_gib": round(can_take / GIB, 2),
                        "note": "the dev box is shared with another project's work; its free space is read, never "
                                "promised"},
            "needs_gib": {a: {k: round(v / GIB, 3) for k, v in x.items()} for a, x in n.items()},
            "capacity_gib": {k: round(v / GIB, 2) for k, v in caps.items()},
            "relocatable_moi_kept_gib": round(movable / GIB, 2), "relocated_in_the_bound_gib": round(moved / GIB, 2),
            "ways": verdict,
            "reading": ("a way stands only if its WORST-CASE peak fits the capacity with full recovery; the existing "
                        "launch and ledger support only 'independent' (a static allowance per pod)")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", default="audit", choices=("audit", "allocator-create", "allocator-record",
                                                               "coordinate", "coordinate-once"))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "allocator-create":
        print(json.dumps({k: v for k, v in allocator_create().items() if k != "members"}, indent=1, default=str))
        return 0
    if a.cmd == "allocator-record":
        print(allocator_record())
        return 0
    if a.cmd == "coordinate-once":
        print(json.dumps(coordinate_round(), indent=1, default=str))
        return 0
    if a.cmd == "coordinate":
        coordinate()
        return 0
    doc = audit(live=True)
    if a.write:
        C.write_json(OUT, doc)
    print(json.dumps({k: doc[k] for k in ("relay_live", "relay_holdings_gib", "quota_shared_with", "dev_box_live",
                                          "dev_box", "capacity_gib", "relocatable_moi_kept_gib", "ways")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
