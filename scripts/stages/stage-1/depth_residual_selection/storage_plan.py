"""The residual arm's storage and retention plan ($0; a plan, authorizes nothing).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_residual_selection/storage_plan.py [--write]

Sizes are the arm's registered checkpoint bytes (the training design: SOB1's depth sizes, the same 16-layer
structure): the bf16 init, the fp32 final, one save point; the training session's relay need is the session gate's
own computation on D's unit (`depth_merge.session.training_relay_need`: max(two-copy rotation peak, end + closeout
archive) + the registered margin) plus its session bundle -- the two-copy overlapping rotation is not reduced.

The walk starts where depth_margin_selection's own plan ends (its ``remaining_from_live``: the relay after both its
trainings and option A's relocations) and from the dev box's LIVE free space less what depth_margin_selection still
brings there (two fp32 finals and their evidence), then applies: the selection (the init kept on the relay, KEEP, as
depth_margin_selection's inits), the training (its whole relay need), the final to its registered placement.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_residual_selection.common import LOGS, REPO, rel  # noqa: E402

GIB = 2 ** 30
SESSION_BUNDLE = 0.06 * GIB            #: measured 2026-12-02 (depth_margin_selection.storage_plan)
EVIDENCE = {"drs_select": 0.5 * GIB, "drs_train": 150 * 2 ** 20}   #: bound; a training's measured 141-150 MB (V2)
DMS_PLAN = REPO / "logs/stages/stage-1/depth_margin_selection/plans/storage_plan.json"


def sizes() -> dict:
    td = json.loads((REPO / "configs/stages/stage-1/depth_residual_selection/training_design.json").read_text())
    return td["arms"]["depth_residual"]["checkpoint_bytes"]


def training_need() -> dict:
    from stages.depth_merge import session as S
    src = json.loads((REPO / "logs/stages/stage-1/single_operator_budget/plans/training_plan_depth_only.json").read_text())
    units = [u for u in src["units"] if int(u["seed"]) == 20260726]
    plan = {**src, "units": units, "unit_order": [u["unit"] for u in units]}
    return S.training_relay_need("depth_residual", plan, {}, sizes())


def plan(dev_free_now: int, dms_to_dev_box: int) -> dict:
    sz = sizes()
    init, final = int(sz["init_bf16"]) + (1 << 20), int(sz["final_fp32"])
    need = training_need()
    dms = json.loads(DMS_PLAN.read_text())["remaining_from_live"]
    relay = int(round(dms["stages"][-1]["relay_headroom_gib_after"] * GIB))
    dev = int(dev_free_now) - int(dms_to_dev_box)
    rows = []
    want = init + GIB + int(SESSION_BUNDLE)
    rows.append({"stage": "drs_select: the init to the relay (KEEP)", "relay_headroom_gib": round(relay / GIB, 3),
                 "relay_need_gib": round(want / GIB, 3), "relay_margin_gib": round((relay - want) / GIB, 3),
                 "fits": relay >= want})
    relay -= init + int(SESSION_BUNDLE)
    dev -= EVIDENCE["drs_select"]
    t_want = int(need["need_bytes"]) + int(SESSION_BUNDLE)
    rows.append({"stage": "drs_train depth_residual (two save points overlapping, the final, the archive)",
                 "relay_headroom_gib": round(relay / GIB, 3), "relay_need_gib": round(t_want / GIB, 3),
                 "relay_margin_gib": round((relay - t_want) / GIB, 3), "fits": relay >= t_want,
                 "gap_gib": round(max(0, t_want - relay) / GIB, 3)})
    relay -= int(need["archive_bytes"]) + int(SESSION_BUNDLE)
    d_want = final + EVIDENCE["drs_train"]
    rows.append({"stage": "the fp32 final to the dev box (registered placement), its relay copy relocated",
                 "dev_free_gib_before": round(dev / GIB, 3), "dev_need_gib": round(d_want / GIB, 3),
                 "dev_margin_gib": round((dev - d_want) / GIB, 3), "fits": dev >= d_want,
                 "gap_gib": round(max(0, d_want - dev) / GIB, 3)})
    return {"schema": "aadistill.stage1.depth_residual_selection.storage_plan/v1",
            "sizes_gib": {k: round(int(v) / GIB, 3) for k, v in sz.items() if k != "rule"},
            "training_session_need_gib": {k: round(v / GIB, 3) for k, v in need.items() if isinstance(v, int)},
            "start": {"relay_headroom_gib": round(int(round(dms["stages"][-1]["relay_headroom_gib_after"] * GIB)) / GIB, 3),
                      "relay_basis": f"{rel(DMS_PLAN)} :: remaining_from_live (live read {dms['read_utc']}), after "
                                     "depth_margin_selection's two trainings and option A's relocations: a PROJECTION",
                      "dev_free_now_gib": round(dev_free_now / GIB, 3),
                      "dev_still_due_from_depth_margin_selection_gib": round(dms_to_dev_box / GIB, 3),
                      "dev_free_gib": round((dev_free_now - dms_to_dev_box) / GIB, 3)},
            "stages": rows, "fits": all(r["fits"] for r in rows),
            "retention": {
                "init": "KEEP on the relay (durable/stage1_depth_residual_selection/depth_residual/init/<digest16>), "
                        "the only copy, registered in depth_merge.storage.INVENTORY_RULES when it exists",
                "save_points": "rotated by the training chain: a new save point is verified on the relay before the "
                               "older one is removed (two overlapping copies at the handoff); the last removed when "
                               "the final is verified",
                "final": "fetched to the dev box at closeout and verified there, then its relay copy relocated (as "
                         "depth_margin_selection's option A: download, manifest and hashes, registration, record and "
                         "tombstone, relay removal, re-check) -- or kept on the relay if the maintainer places it there",
                "evidence": "the sessions' secured evidence on the dev box (~/aad-artifacts/stage1_depth_residual_selection) "
                            "and the small records committed under logs/stages/stage-1/depth_residual_selection",
                "takeover": "a selection takeover needs the secured journal, sums and init record (MBs); a training "
                            "takeover the latest verified save point on the relay (already inside the rotation need)"},
            "options_for_the_gaps": [
                {"option": "place the residual final on the relay (finals_placement 'relay')",
                 "effect": "removes the dev-box need of the final; after the training the relay holds the init and the "
                           "final (rotation released), well inside its headroom", "cost": "$0",
                 "does_not_fix": "the relay gap DURING the training"},
                {"option": "retire depth_margin_selection's two inits from the relay after its trainings (2 x 3.73 GiB)",
                 "effect": "+7.47 GiB relay headroom, closes the training gap",
                 "needs": "a maintainer decision: they are registered KEEP and are the only copies; AGENTS.md 2.5 "
                          "requires a consumer audit and a verified byte-identical rebuild before a rebuildable claim"},
                {"option": "move other dev-box or relay objects", "effect": "depends on the object",
                 "needs": "a maintainer decision; nothing protected is retired to make room without one"},
                {"option": "buy storage", "needs": "not authorized"}],
            "authorizes": "nothing"}


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    sz = sizes()
    dms_due = 2 * (int(sz["final_fp32"]) + EVIDENCE["drs_train"])     #: two DMS finals and their evidence
    doc = plan(shutil.disk_usage(str(Path.home())).free, dms_due)
    print(json.dumps({k: doc[k] for k in ("start", "stages", "fits")}, indent=1))
    if "--write" in a:
        out = LOGS / "plans" / "storage_plan.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {rel(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
