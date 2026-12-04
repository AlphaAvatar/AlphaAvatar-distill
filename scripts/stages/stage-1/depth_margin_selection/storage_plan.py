"""Where every byte of the formal phase lives, session by session, against the live relay and dev-box room ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/storage_plan.py [--write]

Reads the recorded live inventory (``storage/inventory_<utc>.json``: the relay's accepted headroom by the
``would_accept`` bisection, every LFS object, the dev box's ``df``) and walks each OPTION's order of events -- the
generation, the selection with both initializations, the two trainings with their two-copy save-point rotation
(`depth_merge.session.training_relay_need`: max(rotation peak, end + closeout archive) + the registered margin), each
final's placement -- printing every stage's relay headroom against what that stage needs and the dev box's free room.
Every option needs a maintainer decision (none of the named objects meets AGENTS.md 2.5's standing rule); nothing here
moves, deletes or buys anything. A session's own launch gate re-reads the relay live and refuses when it does not fit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import ARMS, LOGS, REPO  # noqa: E402

GIB = 2 ** 30
INVENTORY = LOGS / "storage/inventory_2026-12-03T1020Z.json"
SESSION_BUNDLE = 0.06 * GIB          #: one session's git bundle in the relay's transfer area (measured 2026-12-02)
EVIDENCE = {"dms_generate": 1.0, "dms_select": 0.5, "dms_train": 1.5}


def sizes() -> dict:
    td = json.loads((REPO / "configs/stages/stage-1/depth_margin_selection/training_design.json").read_text())
    return td["arms"][ARMS[0]]["checkpoint_bytes"]


def training_need() -> dict:
    """One arm's first training session (state {}), by the session gate's own computation on D's unit."""
    from stages.depth_merge import session as S
    src = json.loads((REPO / "logs/stages/stage-1/single_operator_budget/plans/training_plan_depth_only.json").read_text())
    units = [u for u in src["units"] if int(u["seed"]) == 20260726]
    plan = {**src, "units": units, "unit_order": [u["unit"] for u in units]}
    return S.training_relay_need(ARMS[0], plan, {}, sizes())


#: the reading the eighth round's option decision was taken on: the options' walk starts there (later readings
#: already hold the selection's inits and option A's removals, which the walk itself applies)
DECISION_READ = "relay_read_2026-12-03T1222Z.json"


def latest_relay(inv: dict, upto: str | None = None) -> tuple[int, str]:
    """The relay headroom of the newest reading (no later than ``upto``'s file name): a later
    ``storage/relay_read_<utc>.json`` (the live bisection alone) over the full inventory's."""
    reads = sorted(r for r in (LOGS / "storage").glob("relay_read_*.json") if upto is None or r.name <= upto)
    if reads:
        r = json.loads(reads[-1].read_text())
        return int(r["headroom_bytes"]), r["read_utc"]
    return int(inv["relay"]["headroom_bytes"]), str(inv["read_utc"])


def walk(inv: dict, option: dict) -> dict:
    sz = sizes()
    init = int(sz["init_bf16"]) + (1 << 20)
    final = int(sz["final_fp32"])
    need = training_need()
    archive = int(need["archive_bytes"])
    margin = int(need["margin_bytes"])
    relay, _when = latest_relay(inv, DECISION_READ)
    dev = int(inv["dev_box"]["df"]["avail_bytes"])
    stages = []

    def step(name, relay_need=0, relay_delta=0, dev_delta=0, note=""):
        nonlocal relay, dev
        stages.append({"stage": name, "relay_headroom_gib": round(relay / GIB, 2),
                       "relay_need_gib": round(relay_need / GIB, 2),
                       "relay_margin_gib": round((relay - relay_need) / GIB, 2) if relay_need else None,
                       "fits": relay >= relay_need, "dev_free_gib_before": round(dev / GIB, 2), "note": note})
        relay -= relay_delta
        dev -= dev_delta
        stages[-1]["dev_free_gib_after"] = round(dev / GIB, 2)
        stages[-1]["relay_headroom_gib_after"] = round(relay / GIB, 2)

    for name, gib_relay, gib_dev, note in option["before"]:
        step(name, relay_delta=-int(gib_relay * GIB), dev_delta=int(gib_dev * GIB), note=note)
    step("dms_generate", relay_need=SESSION_BUNDLE, relay_delta=SESSION_BUNDLE,
         dev_delta=int(EVIDENCE["dms_generate"] * GIB), note="evidence (sealed shards) to the dev box; nothing to the relay")
    step("dms_select", relay_need=2 * init + margin + SESSION_BUNDLE, relay_delta=2 * init + SESSION_BUNDLE,
         dev_delta=int(EVIDENCE["dms_select"] * GIB), note="both inits put on the relay with their handoff")
    held_inits = 2 * init
    for k, arm in enumerate(ARMS):
        if option.get("init_off_relay_during_first") and k == 0:
            step(f"move {ARMS[1]} init to the dev box", relay_delta=-init, dev_delta=init,
                 note="fetched and verified on the dev box, then its relay copy removed (the dev box copy becomes "
                      "the only one until it is put back)")
            held_inits -= init
        if option.get("init_off_relay_during_first") and k == 1:
            step(f"put {arm} init back on the relay", relay_need=init + margin, relay_delta=init, dev_delta=-init,
                 note="uploaded from the dev box at its 0.72 MB/s uplink (~1.5 h, $0), verified, then the dev box copy "
                      "removed")
        step(f"dms_train {arm}", relay_need=int(need["need_bytes"]) + SESSION_BUNDLE,
             relay_delta=final + archive + SESSION_BUNDLE, dev_delta=int(EVIDENCE["dms_train"] * GIB),
             note="two-copy save-point rotation; ends holding the final and the closeout archive")
        step(f"{arm} final to the dev box", relay_delta=-final, dev_delta=final,
             note="closeout fetches and verifies it (placement dev_box); its relay copy is relocated under the decision")
    ok = all(s["fits"] for s in stages) and all(s["dev_free_gib_after"] > 0 for s in stages)
    return {"option": option["name"], "decisions": option["decisions"], "fits": ok,
            "min_relay_margin_gib": min(s["relay_margin_gib"] for s in stages if s["relay_margin_gib"] is not None),
            "min_dev_free_gib": min(s["dev_free_gib_after"] for s in stages), "stages": stages}


OPTIONS = [
    {"name": "A: relocate the V2-D final and the v1-new init to the dev box; retire the rebuildable session bundles",
     "before": [("relocate the V2-D final (b5d60710, 7.465 GiB) relay -> dev box", 7.465, 7.465,
                 "fetched, re-hashed, registered, then its relay copy tombstoned (relocate_relay_finals.py)"),
                ("relocate the v1-new init (1d556a8d, 4.108 GiB) relay -> dev box", 4.108, 4.108,
                 "the same procedure"),
                ("retire 21 rebuildable aad_autoinit session bundles (1.178 GiB)", 1.178, 0.0,
                 "under the 2026-11-26 bundle rule (each commit is on a pushed ref), if the maintainer confirms it")],
     "decisions": ["relocate the V2-D final to the dev box (the maintainer kept V2 finals; relocation keeps the bytes)",
                   "relocate the v1-new init to the dev box (kept 2026-11-29)",
                   "confirm the bundle rule for the 21 rebuildable session bundles",
                   "each DMS final relocated to the dev box after its session"]},
    {"name": "C: buy relay storage (no relocation of earlier objects)",
     "before": [("relay storage purchase: +14 GiB", 14.0, 0.0, "the maintainer's purchase; a provider action")],
     "decisions": ["buy at least 14 GiB of relay storage (12.6 GiB fits with no margin)", "each DMS final relocated to the dev box after its session"]},
    {"name": "none: no decision (for reference)", "before": [], "decisions": []},
]


def remaining(relay_headroom: int, dev_free: int, read_utc: str, evidence_bytes: int = 150 * 2 ** 20) -> dict:
    """The steps still ahead, from a LIVE reading taken after the selection and option A's relay removals: each arm's
    training (its whole relay need), then its final fetched to the dev box and its relay copy relocated, before the
    next training starts. ``evidence_bytes``: a training session's secured evidence (V2's measured 141-150 MB)."""
    sz = sizes()
    final = int(sz["final_fp32"])
    need = training_need()
    relay, dev, rows = int(relay_headroom), int(dev_free), []
    for arm in ARMS:
        want = int(need["need_bytes"]) + int(SESSION_BUNDLE)
        rows.append({"stage": f"dms_train {arm}", "relay_headroom_gib": round(relay / GIB, 3),
                     "relay_need_gib": round(want / GIB, 3), "relay_margin_gib": round((relay - want) / GIB, 3),
                     "fits": relay >= want})
        relay -= final + int(need["archive_bytes"]) + int(SESSION_BUNDLE)
        dev -= evidence_bytes + final
        relay += final
        rows.append({"stage": f"{arm} final to the dev box, relay copy relocated", "relay_headroom_gib_after":
                     round(relay / GIB, 3), "dev_free_gib_after": round(dev / GIB, 3), "fits": dev > 0})
    return {"read_utc": read_utc, "relay_headroom_gib": round(relay_headroom / GIB, 3),
            "dev_free_gib": round(dev_free / GIB, 3), "fits": all(r["fits"] for r in rows),
            "min_relay_margin_gib": min(r["relay_margin_gib"] for r in rows if "relay_margin_gib" in r),
            "dev_free_gib_at_end": round(dev / GIB, 3), "stages": rows,
            "rule": "each training's need is max(two-copy rotation peak, end + closeout archive) + the registered "
                    "margin + its session bundle; the session's own gate re-reads the relay live"}


def plan() -> dict:
    inv = json.loads(INVENTORY.read_text())
    sz = sizes()
    need = training_need()
    return {"schema": "aadistill.stage1.depth_margin_selection.storage_plan/v1",
            "inventory": {"path": str(INVENTORY.relative_to(REPO)), "read_utc": inv["read_utc"],
                          "relay_headroom_gib": inv["relay"]["headroom_gib"], "relay_used_gib": inv["relay"]["used_lfs_gib"],
                          "dev_box_free_gib": inv["dev_box"]["df"]["avail_gib"]},
            "relay_headroom_used": {"gib": round(latest_relay(inv, DECISION_READ)[0] / GIB, 3),
                                    "read_utc": latest_relay(inv, DECISION_READ)[1]},
            "sizes_gib": {k: round(int(v) / GIB, 3) for k, v in sz.items() if k != "rule"},
            "training_session_need": {k: (round(v / GIB, 2) if isinstance(v, int) else v) for k, v in need.items()
                                      if k != "trace"},
            "clause_2_5": "no named object meets the standing rule (inventory :: eligibility_summary): every relay and "
                          "dev-box weight object is held by a registry protection or an explicit maintainer keep",
            "options": [walk(inv, o) for o in OPTIONS],
            "rule": "never delete the only durable copy before its replacement is verified; a relocation is fetch, "
                    "re-hash, register, then the relay copy's tombstone; every session's gate re-reads the relay live",
            "authorizes": "nothing"}


def main(argv=None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    doc = plan()
    for o in doc["options"]:
        print(f"{o['option'][:70]:72s} fits={o['fits']} relay margin {o['min_relay_margin_gib']} GiB, "
              f"dev box min free {o['min_dev_free_gib']} GiB")
    i = a.index("--remaining") if "--remaining" in a else -1
    if i >= 0:
        import shutil
        head, when = latest_relay({})
        doc["remaining_from_live"] = remaining(head, shutil.disk_usage(Path.home() / "aad-artifacts").free, when)
        r = doc["remaining_from_live"]
        print(f"remaining from {when}: fits={r['fits']} relay margin {r['min_relay_margin_gib']} GiB, dev box free "
              f"at the end {r['dev_free_gib_at_end']} GiB")
    if "--write" in a:
        (LOGS / "plans/storage_plan.json").write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
