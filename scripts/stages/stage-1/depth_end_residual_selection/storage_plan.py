"""The end-residual arm's storage and retention plan ($0; a plan, authorizes nothing; nothing is deleted or moved).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_end_residual_selection/storage_plan.py [--write]

Sizes are the arm's registered checkpoint bytes (the training design: SOB1's depth sizes, the same 16-layer
structure). The training's relay rotation is the session gate's own computation on D's unit
(`depth_merge.session.training_relay_need`): a new save point is uploaded and verified while the previous one still
exists (two overlapping copies), the final is uploaded while the last save point still exists, then the save points
are retired; the registered 1 GiB margin is required on top of the peak. The rotation is not reduced.

The walk starts from the relay's LIVE headroom (``storage/relay_read_<utc>.json``: the LFS batch endpoint bisection,
nothing stored) and the dev box's live free space, and follows the ORDER in which this arm's objects exist
(`relay_timeline`): the peak is the largest set held at one time. The init and the final are KEPT on the relay for
review and a possible second seed (the design's proposed placement); the dev box receives the evidence only.

Where the walk does not fit, the plan lists the gap and the objects whose relocation or retirement would close it,
each with its copies, retention, consumers and what it frees; the choice is the maintainer's.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_end_residual_selection.common import LOGS, REPO, rel  # noqa: E402

GIB = 2 ** 30
SESSION_BUNDLE = int(0.06 * GIB)        #: measured 2026-12-02 (depth_margin_selection.storage_plan)
CONFIG = 1 << 20                        #: the init's config.json and the record (bounded)
#: the dev box during a session (its PEAK): the launch gate's own bound (`depth_merge.session.evidence_bound_gib`:
#: the evidence, the pull archive and the teardown archive; selection 0.5 GiB, training 1.5 GiB); and what each session
#: LEAVES there long term (retained, measured: depth_residual_selection's selection 29 MB, its training 152 MB;
#: depth_margin_selection's trainings 121-145 MB), bounded conservatively
def evidence_peak(kind: str) -> int:
    from stages.depth_end_residual_selection import launch as L
    from stages.depth_merge import session as S
    return int(S.evidence_bound_gib(kind, L.VARIANT) * GIB)


EVIDENCE_RETAINED = {"ders_select": int(0.1 * GIB), "ders_train": int(0.25 * GIB)}
RELAY_READ = LOGS / "storage/relay_read_2026-12-06T1048Z.json"
INVENTORY = LOGS / "storage/inventory_2026-12-06T1048Z.json"
DEV_MARGIN_GIB = 3.5                    #: the dev-box margin a relocation must leave (depth_residual_selection, 2026-12-05)
#: relay objects a decision could relocate or retire to make room (the live inventory's KEEP groups this arm does not
#: need), each the ONLY copy; nothing here is moved or deleted by this plan
CANDIDATES = [
    {"object": "depth_residual_selection's trained final (e5797762..., relay durable/stage1_depth_residual_selection/"
               "depth_residual/depth_residual-s20260726/final/e57977624dc002f6)",
     "bytes": 8015407104 + CONFIG, "copies": "UNIQUE (the relay copy only)",
     "retention": "kept on the relay by the maintainer's third brief of 2026-12-04; how long is the open decision of "
                  "depth_residual_selection REPORT.md section 9",
     "consumers": "none planned: its evaluation is complete and its sealed sets are on the dev box; a second seed of "
                  "the residual arm would start from the init, not the final"},
    {"object": "depth_residual_selection's init (04f38895..., relay durable/stage1_depth_residual_selection/"
               "depth_residual/init)",
     "bytes": 4007703552 + CONFIG, "copies": "UNIQUE",
     "retention": "as above (REPORT.md section 9 of depth_residual_selection)",
     "consumers": "a second seed of the residual arm (not recommended in its report; the maintainer's decision); its "
                  "identity is bound by its init record and this arm's reuse rule (the record, not the bytes)"},
    {"object": "depth_margin_selection's pure-gradient init (relay durable/stage1_depth_margin_selection/"
               "depth_margin_grad/init)",
     "bytes": 4007703552 + CONFIG, "copies": "UNIQUE",
     "retention": "KEEP ('the training session stages it from here, its only copy'); its training is complete",
     "consumers": "a second seed of the pure-gradient arm (none proposed); identity by its init record"},
    {"object": "depth_margin_selection's real-margin init (relay durable/stage1_depth_margin_selection/"
               "depth_margin_real/init)",
     "bytes": 4007703552 + CONFIG, "copies": "UNIQUE",
     "retention": "KEEP; the real-margin arm's second seed is an open maintainer decision",
     "consumers": "a possible second seed of the real-margin arm would stage it from the relay"}]


#: dev-box room: on 2026-12-06 the maintainer retired six dev-box weight files (37.44 GiB; logs/maintenance/decisions.md,
#: tombstones devbox_20261206_*), which is what made the relay -> dev-box relocation of R1-R3 executable; nothing else on
#: the dev box is proposed here
DEV_ROOM_RETIRED = {"decision": "logs/maintenance/decisions.md, 2026-12-06 (UTC): six checkpoint weight files retired",
                    "tombstones": "logs/maintenance/inventories/checkpoint_tombstones.json :: devbox_20261206_*",
                    "freed_gib": 37.44}


def sizes() -> dict:
    td = json.loads((REPO / "configs/stages/stage-1/depth_end_residual_selection/training_design.json").read_text())
    return td["arms"]["depth_end_residual"]["checkpoint_bytes"]


def training_need() -> dict:
    from stages.depth_merge import session as S
    src = json.loads((REPO / "logs/stages/stage-1/single_operator_budget/plans/training_plan_depth_only.json").read_text())
    units = [u for u in src["units"] if int(u["seed"]) == 20260726]
    plan = {**src, "units": units, "unit_order": [u["unit"] for u in units]}
    return S.training_relay_need("depth_end_residual", plan, {}, sizes())


def g(b: int) -> float:
    return round(b / GIB, 3)


def relay_timeline(start: int, freed_before_training: int = 0) -> list[dict]:
    """What the arm holds on the relay at each point, in the order the objects exist, with the init and the final
    kept on the relay: the headroom, and the margin against the registered 1 GiB where a session gate asks for it."""
    sz, need = sizes(), training_need()
    init, sp, final, archive = int(sz["init_bf16"]) + CONFIG, int(sz["save_point"]), int(sz["final_fp32"]), int(need["archive_bytes"])
    margin = int(need["margin_bytes"])
    rows = []

    def row(point, held: dict, gate: bool, freed: int = 0, need_extra: int = 0):
        h = start + freed - sum(held.values())
        r = {"point": point, "held": {k: g(v) for k, v in held.items()}, "held_gib": g(sum(held.values())),
             "headroom_gib": g(h)}
        if gate:
            r.update(margin_gib=g(h - margin), fits_with_registered_margin=h >= margin,
                     gap_gib=g(max(0, margin - h)))
        rows.append(r)
    sel = {"init": init, "selection bundle": SESSION_BUNDLE}
    row("1. selection done, the init handed off (KEEP)", sel, True)
    f = freed_before_training
    train = {**sel, "training bundle": SESSION_BUNDLE}
    row("2. two save points overlapping while the newer is uploaded and verified (the peak)",
        {**train, "save point k": sp, "save point k+1": sp}, True, f)
    row("3. the final uploaded, verified and handed off while the last save point still exists",
        {**train, "last save point": sp, "final": final}, True, f)
    row("4. the last save point retired; the closeout archive", {**train, "final": final, "archive": archive}, False, f)
    row("5. kept long term: the init and the final (bundles retired under the bundle rule)",
        {"init": init, "final": final, "archive": archive}, False, f)
    return rows


def plan(dev_free_now: int) -> dict:
    rr = json.loads(RELAY_READ.read_text())
    relay0 = int(rr["headroom_bytes"])
    base = relay_timeline(relay0)
    peak = next(r for r in base if r["point"].startswith("2."))
    gap = int(round(peak["gap_gib"] * GIB))
    peak = {k: evidence_peak(k) for k in EVIDENCE_RETAINED}
    kept = sum(EVIDENCE_RETAINED.values())
    #: the lowest the dev box goes: the selection's evidence retained while the training session's peak is held
    dev_low = int(dev_free_now) - EVIDENCE_RETAINED["ders_select"] - peak["ders_train"]
    dev_r = int(dev_free_now) - kept                         #: after both sessions, their evidence retained
    dev_box = {"peak_gib": {k: g(v) for k, v in peak.items()}, "retained_gib": {k: g(v) for k, v in EVIDENCE_RETAINED.items()},
               "lowest_free_during_the_sessions_gib": g(dev_low), "free_after_both_sessions_gib": g(dev_r),
               "gates_pass": int(dev_free_now) >= peak["ders_select"] and dev_low >= 0,
               "rule": "each session's launch gate asks for its peak bound (selection 0.5 GiB, training 1.5 GiB: "
                       "evidence, pull archive and teardown archive); after its closeout the session leaves only its "
                       "retained evidence; a relocation into the dev box is checked against the lowest point"}
    options = []
    for name, pick in (("R1: depth_residual_selection's final and init", (0, 1)),
                       ("R2: depth_margin_selection's two inits and depth_residual_selection's init", (1, 2, 3)),
                       ("R3: depth_residual_selection's final and the pure-gradient init", (0, 2))):
        freed = sum(int(CANDIDATES[i]["bytes"]) for i in pick)
        tl = relay_timeline(relay0, freed)
        options.append({"option": name, "objects": [CANDIDATES[i]["object"] for i in pick], "frees_gib": g(freed),
                        "peak_margin_after_gib": next(r for r in tl if r["point"].startswith("2."))["margin_gib"],
                        "fits": all(r.get("fits_with_registered_margin", True) for r in tl),
                        "as_relocation_to_the_dev_box": {
                            "dev_box_needs_gib": g(freed), "dev_box_lowest_free_before_gib": g(dev_low),
                            "executable": dev_low - freed >= DEV_MARGIN_GIB * GIB,
                            "why_not": None if dev_low - freed >= DEV_MARGIN_GIB * GIB else
                            f"the dev box would keep {g(dev_low - freed)} GiB, below the {DEV_MARGIN_GIB} GiB margin "
                            "(it is shared with another project)"},
                        "as_retirement": "deletion under AGENTS.md 2.5's standing rule needs the maintainer's retention "
                                         "decision first (each object is the only copy and KEEP); not proposed here"})
    r1 = int(options[0]["frees_gib"] * GIB)
    room = int(r1 + DEV_MARGIN_GIB * GIB - dev_low)
    dev_room = {"to_relocate_R1_instead_of_retiring_it": {
        "dev_box_room_needed_gib": g(max(0, room)),
        "rule": f"at its lowest during the sessions the dev box keeps {g(dev_low)} GiB; R1 ({options[0]['frees_gib']} "
                f"GiB) plus the {DEV_MARGIN_GIB} GiB margin " + (f"needs {g(room)} GiB more" if room > 0 else
                                                                 f"fits, leaving {g(dev_low - r1)} GiB"),
        "made_by": DEV_ROOM_RETIRED}}
    options.append({"option": "R4: buy relay storage", "frees_gib": None,
                    "need_gib": g(gap), "note": "not authorized in this round (the brief: no storage purchase)"})
    options.append({"option": "R5: run the selection now, hold the training until a storage decision",
                    "note": "the selection needs only the init and the margin (point 1 fits); the training session's "
                            "relay gate refuses until the peak fits; if the built init is an existing condition's, "
                            "tensor for tensor, no training (and no peak) exists"})
    return {"schema": "aadistill.stage1.depth_end_residual_selection.storage_plan/v1",
            "sizes_gib": {k: g(int(v)) for k, v in sizes().items() if k != "rule"},
            "training_session_need_gib": {k: g(v) for k, v in training_need().items() if isinstance(v, int)},
            "start": {"relay_headroom_gib": rr["headroom_gib"], "relay_used_gib": rr["used_gib"],
                      "relay_basis": f"{rel(RELAY_READ)} (live read {rr['read_utc']}); every session gate re-reads "
                                     "the relay live", "inventory": rel(INVENTORY),
                      "dev_free_now_gib": g(dev_free_now)},
            "final_on_the_relay": {
                "timeline": base, "fits": all(r.get("fits_with_registered_margin", True) for r in base),
                "selection_fits": base[0]["fits_with_registered_margin"],
                "training_peak_gap_gib": g(gap),
                "dev_box": {"needs": "the two sessions' evidence only: their peak while a session runs, their "
                                     "retained evidence after it", **dev_box, "fits": dev_box["gates_pass"]}},
            "options_to_close_the_training_gap": options,
            "dev_box_room": dev_room,
            "candidates": CANDIDATES,
            "not_proposed": ["deleting or relocating any protected product in this round (the brief)",
                             "reducing the two-copy rotation", "buying storage (not authorized)",
                             "the V2-M and v1-new finals (KEEP by the maintainer, 2026-11-29/30)",
                             "the pod wheelhouses (every session installs from them)", "the permanent controls"],
            "retention": {
                "init": "KEEP on the relay (durable/stage1_depth_end_residual_selection/depth_end_residual/init/"
                        "<digest16>), the only copy; the training stages it from there; kept for review and a possible "
                        "second seed",
                "save_points": "rotated by the training chain (two overlapping copies); the last removed when the final "
                               "is verified; a training retry resumes from this arm's latest verified save point",
                "final": "KEEP on the relay (design storage.finals_placement, proposed; the training chain's retain "
                         "checks its LFS sha256 there) for review and a possible second seed",
                "evidence": "secured to the dev box (~/aad-artifacts/stage1_depth_end_residual_selection): the "
                            "selection's journal, sums, preflight and init record; the training's logs and both modes' "
                            "complete evaluation sets; the small records committed under "
                            "logs/stages/stage-1/depth_end_residual_selection",
                "takeover": "selection: the secured journal, sums and init record (MBs); training: the latest verified "
                            "save point, inside the rotation above"},
            "authorizes": "nothing"}


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    doc = plan(shutil.disk_usage(str(Path.home())).free)
    print(json.dumps({k: doc[k] for k in ("start", "final_on_the_relay", "options_to_close_the_training_gap",
                                          "dev_box_room")},
                     indent=1))
    if "--write" in a:
        out = LOGS / "plans" / "storage_plan.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {rel(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
