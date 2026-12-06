#!/usr/bin/env python3
"""The end-residual arm's training plan: DMR1's derivation (`depth_merge.plan`) from the arm's committed init record ($0),
and, until that record exists, its TEMPLATE with the initialization PENDING_BINDING.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_end_residual_selection/plan.py \\
        template [--write]                       # every field of the plan except the init's, which are PENDING_BINDING
    ... plan.py adopt --arm depth_end_residual --from <the selection session's secured store/out>
    ... plan.py reuse --init-record <committed init record>   # is the init an existing condition's, tensor for tensor?
    ... plan.py --arm depth_end_residual --init-record logs/stages/stage-1/depth_end_residual_selection/inits/depth_end_residual/init_record.json --write

The unit is SOB1's depth unit of seed 20260726 (the plan the training design pins by sha256) with only
``training.changed_fields`` replaced -- the run name, the student path, the output directory and the initialization's
lineage; every other field (pack, data order, packing, context, losses, optimizer, schedule, batch, trainable
parameters, evaluation, save points) is compared and must be D's (`depth_merge.plan.derive`). The init record must be
COMPLETE and durable (`inits.record_problems`); a tensor-identical init reuses its condition (`reuse`) and has no plan.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_end_residual_selection.common import ARM, ARMS, LOGS, DERSError, design  # noqa: E402

TEMPLATE = LOGS / "plans" / "training_plan_template_depth_end_residual.json"
PENDING = "PENDING_BINDING"


def init_record_path(arm: str) -> Path:
    return LOGS / "inits" / arm / "init_record.json"


def adopt(arm: str, secured_out: Path) -> Path:
    """The selection session's secured init record copied where the derivation reads it (COMPLETE and durable only,
    never over a different committed record)."""
    import shutil
    from stages.depth_end_residual_selection import inits as I
    src = Path(secured_out) / "inits" / f"init_record_{arm}.json"
    rec = json.loads(src.read_text())
    bad = I.record_problems(arm, rec)
    if bad:
        raise DERSError(f"{src}: not adoptable: {bad}")
    dest = init_record_path(arm)
    if dest.is_file() and dest.read_bytes() != src.read_bytes():
        raise DERSError(f"{dest} already holds another init record; refusing to replace it")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return dest


def template() -> dict:
    """The plan the derivation will write, with the initialization fields PENDING_BINDING (nothing fabricated): the
    SOB1 depth unit with the run name, paths and the arm's name replaced, and the comparison against that unit."""
    from stages.depth_merge import common as DC
    from stages.depth_merge import plan as PL
    from stages.teacher_parent_initialization.plan import differences
    before = DC.bind_for(ARM)
    try:
        d = DC.design_of(ARM)
        src = PL.source_plan()
        seeds = PL.seeds_of(d, ARM)
        pod = d["storage"]["pod_root"]
        units = []
        for u in (x for x in src["units"] if int(x["seed"]) in seeds):
            a = copy.deepcopy(u)
            name = PL.unit_name(ARM, u["seed"])
            a["unit"], a["arm"] = name, ARM
            c = a["config"]
            c["run_name"] = f"dmr1_{name}"
            c["student_path"] = f"{pod}/init/{ARM}"
            c["out_dir"] = f"{pod}/{PL.UNITS_DIR}/{name}/train"
            c["lineage"]["initialization"] = {
                "root_teacher": {"model_id": d["teacher"]["model"], "revision": d["teacher"]["revision"]},
                "model_safetensors_sha256": PENDING, "provenance": {"record": PENDING, "record_sha256": PENDING}}
            a["initialization"] = {"artifact_digest": PENDING, "relay": PENDING, "init_record": PENDING}
            reg = d["arms"][ARM]["checkpoint_bytes"]
            a["bytes"] = {"save_point": int(reg["save_point"]), "final": int(reg["final_fp32"]),
                          "init": int(reg["init_bf16"])}
            diff = differences(u["config"], c)
            out = PL.outside(diff, PL.allowed_fields(d, ARM))
            if out:
                raise DERSError(f"{name}: fields outside the declared changes differ from SOB1's depth unit: {out}")
            a["template_check"] = {"differs_from_sob1_depth_unit": diff, "outside_declared": out, "sob1_unit": u["unit"]}
            units.append(a)
    finally:
        from stages.single_operator_budget import common as SC
        SC.restore(before)
    return {"schema": "aadistill.stage1.depth_end_residual_selection.training_plan_template/v1", "arm": ARM,
            "status": f"TEMPLATE: the initialization is {PENDING} (no init exists; the plan is derived from the "
                      "COMPLETE init record after the selection, by depth_merge/plan.py)",
            "source_plan": design()["training"]["source_plan"],
            "units": units, "authorizes": "nothing"}


def main(argv=None) -> int:
    from stages.depth_merge import plan as PL
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["template"]:
        doc = template()
        text = json.dumps(doc, indent=1) + "\n"
        if "--write" in a:
            TEMPLATE.parent.mkdir(parents=True, exist_ok=True)
            TEMPLATE.write_text(text)
            print(f"wrote {TEMPLATE.relative_to(REPO)}")
        else:
            same = TEMPLATE.is_file() and TEMPLATE.read_text() == text
            print("the template is the generated one" if same else "REFUSED: the template is not generated")
            return 0 if same else 1
        return 0
    if a[:1] == ["adopt"]:
        import argparse
        ap = argparse.ArgumentParser(prog="plan.py adopt")
        ap.add_argument("--arm", required=True, choices=ARMS)
        ap.add_argument("--from", dest="src", required=True, help="the selection session's secured <scr>/store/out")
        x = ap.parse_args(a[1:])
        print(adopt(x.arm, Path(x.src)))
        return 0
    if a[:1] == ["reuse"]:
        from stages.depth_end_residual_selection import reuse as RU
        rec = Path(a[a.index("--init-record") + 1])
        print(json.dumps(RU.write(rec, LOGS / "plans" / "reuse_check.json"), indent=1))
        return 0
    if "--arm" in a and a[a.index("--arm") + 1] not in ARMS:
        raise DERSError(f"{a[a.index('--arm') + 1]!r} is not this experiment's arm")
    if "--init-record" in a:
        from stages.depth_end_residual_selection import reuse as RU
        m = RU.match(json.loads(Path(a[a.index("--init-record") + 1]).read_text()))
        if m["reuse"]:
            raise DERSError(f"the init is {m['reuse']}'s, tensor for tensor: reuse that condition, derive no plan")
    return PL.main(a)


if __name__ == "__main__":
    raise SystemExit(main())
