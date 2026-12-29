#!/usr/bin/env python3
"""MOI's training plans ($0, dev box) and their leaf-by-leaf differences from the completed Q24 + MOS seed-20260726
plan (MOS's frozen formal plan).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/plans.py \\
        {write [--formal-hybrid] | check | diff}

* **Q24 + MOS seed 20260801** -- FORMAL now: `depth_merge.plan.derive` of ``mos_q24`` under the registered second-seed
  design from FAA's adopted Q24 init record (the untrained bytes 1d37d5f9...), the coefficient MOS's frozen 3.8
  (`coefficients.seed2_problems`). Every leaf that differs from seed 1's frozen plan is listed with its reason
  (``results/moi_plan_diff_seed2.json``): the seed and what it derives, this round's names / paths / relay root, the
  design binding and the source unit's name; any other difference refuses. The implementation identity is NOT in a
  plan: the session runs this tree, whose ``module_output.py`` differs from seed 1's (``results/moi_mos_compat.json``),
  and that difference is listed here beside the leaves, never hidden.
* **The hybrid** -- EXPECTED until its init is adopted and its coefficient frozen: the same derivation with the init's
  identity and the weight null (no issue, launch or driver accepts it); its formal plan (``--formal-hybrid``) is
  derived from the adopted record and must differ from the expected one only in those fields. Every leaf it differs
  from Q24 + MOS seed 1's plan in is listed with its reason (``results/moi_plan_diff_hybrid.json``): the study's
  item-by-item difference from the comparator.
* **What the seed changes** (`seed_effects`): the training data order and the validation order (the trainer's
  ``epoch_permutation`` and the validation shuffle), nothing else; the pack, its own packing shuffle and the evaluation
  sampling seeds are unchanged.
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

SCHEMA = "aadistill.stage1.multi_operator_initialization.plan_diff/v1"
SEED, RUN, INIT, TERM, STRUCT, DESIGN = ("seed", "run_identity", "initialization", "objective", "structure",
                                         "design_binding")
#: seed 2's leaves that may differ from seed 1's frozen plan, by prefix -> (category, why)
SEED2_REASONS = {
    "units.0.seed": (SEED, "the training seed"),
    "units.0.config.seed": (SEED, "the training seed (the trainer's data order and validation order)"),
    "units.0.unit": (SEED, "the unit name (arm + seed)"),
    "units.0.config.run_name": (RUN, "the run name: this round's prefix and the unit name"),
    "units.0.config.student_path": (RUN, "the pod path the SAME untrained Q24 bytes are placed at (this round's pod "
                                         "root); lineage.initialization and initialization.* are unchanged"),
    "units.0.config.out_dir": (RUN, "the unit's training directory on the pod (this round's pod root)"),
    "units.0.effective_schedule.data_order": (SEED, "the description of the seed's data order (per-epoch randperm "
                                                    "seeded by the training seed)"),
    "unit_order": (SEED, "the one unit of this seed"),
    "pod_root": (RUN, "this round's pod root"),
    "relay_prefix_root": (RUN, "this round's relay root (the pair driver passes one root for both arms)"),
    "study_id": (RUN, "the study whose session trains it (MOI)"),
    "design_sha256": (DESIGN, "the registered second-seed design"),
    "training_design": (DESIGN, "the registered second-seed design (path and sha256)"),
    "derived_from": (DESIGN, "the source plan: SOB1's FFN + attention plan, which holds the unit of this seed"),
    "derivation_checks": (DESIGN, "derived: this derivation's comparison with SOB1's unit of the same seed"),
    "seed_decision": (SEED, "the decision that adds this seed"),
    "seed_policy": (SEED, "the second-seed design's one-seed rule"),
}
#: the hybrid's leaves that may differ from Q24 + MOS seed 1's plan -> (category, why)
HYBRID_REASONS = {
    "units.0.unit": (RUN, "the unit name (arm + seed)"),
    "units.0.arm": (RUN, "the arm"), "arm": (RUN, "the arm"),
    "units.0.config.run_name": (RUN, "the run name"),
    "units.0.config.student_path": (RUN, "the pod path of the hybrid's init"),
    "units.0.config.out_dir": (RUN, "the unit's training directory"),
    "units.0.config.lineage.initialization": (INIT, "the hybrid's untrained init (width -> depth from the original "
                                                    "teacher); null in the expected plan"),
    "units.0.initialization": (INIT, "the init's artifact digest and relay copy (null in the expected plan), its "
                                     "recurrent config and the schedule (structure.json :: hybrid.depth)"),
    "units.0.bytes": (STRUCT, "the hybrid's checkpoint sizes (structure.json)"),
    "units.0.config.loss.module_output.layers": (TERM, "logical_position: each logical call against the teacher "
                                                       "layer of that position (same_index cannot read a schedule)"),
    "units.0.config.loss.module_output.weight": (TERM, "the hybrid's own coefficient, calibrated on its init (null "
                                                       "until measured): never 3.8 by default"),
    "units.0.config.stage": (STRUCT, "the training execution stage a recurrent unit carries (the same value)"),
    "status": (INIT, "EXPECTED until the init is adopted and the coefficient frozen"),
    "coefficient": (TERM, "the coefficient's binding: the hybrid's own record (null while EXPECTED)"),
    "init_record": (INIT, "the hybrid's adopted init record (null while EXPECTED)"),
    "engine_validation": (STRUCT, "U-FL's engine check for a recurrent model, run in the hybrid's own session"),
    "execution": (RUN, "the same trainer environment (expandable segments) from this round's execution file"),
    "unit_order": (RUN, "the arm's one unit"), "pod_root": (RUN, "this round's pod root"),
    "relay_prefix_root": (RUN, "this round's relay root"), "study_id": (RUN, "the study"),
    "design_sha256": (DESIGN, "this round's design"),
    "derived_from": (DESIGN, "the source plan: the completed Q24 + MOS plan itself"),
    "derivation_checks": (DESIGN, "derived: this derivation's comparison with the Q24 + MOS unit"),
    "seed_policy": (RUN, "this design's one-seed rule text"),
}
#: the robust recipe's plan against round 1's FORMAL hybrid plan (the stopped lambda = 0.019 training): every leaf that
#: may differ -> (category, why); the recipe changes the auxiliary term's recipe and the run's identity, nothing else
ROBUST_REASONS = {
    "units.0.config.loss.module_output.weight": (TERM, "the robust recipe's frozen 7.2 (robust_coefficient.json), "
                                                       "replacing 0.019 (the full MOS's, round 1)"),
    "units.0.config.loss.module_output.excluded_terms": (TERM, "the frozen persistent-outlier set "
                                                               "(robust_exclusion.json): the robust MOS"),
    "units.0.config.loss.module_output.diagnose_excluded": (TERM, "the excluded terms read without gradient on the "
                                                                  "same forwards (logs only)"),
    "units.0.config.run_name": (RUN, "the recipe's own run name (its run_name_prefix)"),
    "coefficient": (TERM, "the binding of the frozen robust coefficient (record, sha256, weight)"),
    "design_sha256": (DESIGN, "the recipe's design (robust_recipe_design.json)"),
    "training_design": (DESIGN, "the plan's binding of the registered extra design it trains under (path, sha256)"),
    "relay_prefix_root": (RUN, "the recipe's own relay root: no prefix of the stopped training is shared"),
    "derived_from": (DESIGN, "the source plan's binding under the recipe's design"),
    "derivation_checks": (DESIGN, "derived: this derivation's comparison with its source unit"),
}


def robust_path() -> Path:
    from stages.depth_merge import plan as PL
    return PL.out_path(C.hybrid_arm(), C.rel(C.ROBUST_RECIPE))


def robust(root: Path = C.REPO) -> dict:
    """The robust recipe's formal plan: the hybrid's adopted init under the recipe's design (its coefficient standing,
    `coefficients.problems` -> `robust_recipe.coefficient_problems`)."""
    from stages.depth_merge import plan as PL
    from stages.multi_operator_initialization import inits as I
    return PL.derive(C.hybrid_arm(root), Path(root) / I.adopted_path(C.hybrid_arm(root)), root,
                     design=C.rel(C.ROBUST_RECIPE))


def robust_diff(doc: dict, root: Path = C.REPO) -> dict:
    """Every leaf the robust plan differs from round 1's committed formal hybrid plan in, with its reason; a leaf no
    reason allows refuses (`ok` false)."""
    old = C.read_json(Path(root) / C.rel(hybrid_formal_path()))
    d = leaf_diff(doc, old, ROBUST_REASONS, "robust")
    for row in d["leaves"]:
        row["round_1_formal"] = row.pop("seed_1")
    return {"schema": SCHEMA, "what": "the robust recipe's plan against round 1's formal hybrid plan (lambda 0.019, "
                                      "full MOS; its training stopped by the maintainer)", **d}


#: a FORMAL hybrid plan may differ from its EXPECTED plan only in these leaves
FORMAL_ONLY = ("status", "coefficient", "init_record", "units.0.config.lineage.initialization",
               "units.0.initialization.artifact_digest", "units.0.initialization.relay",
               "units.0.config.loss.module_output.weight", "units.0.initialization.init_record")


def _flat(o, prefix: str = "") -> dict:
    if isinstance(o, dict) and o:
        out = {}
        for k, v in o.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
        out = {}
        for i, v in enumerate(o):
            out.update(_flat(v, f"{prefix}.{i}"))
        return out
    return {prefix: o}


def _reason(leaf: str, table: dict):
    return next((r for k, r in sorted(table.items(), key=lambda kv: -len(kv[0]))
                 if leaf == k or leaf.startswith(k + ".")), None)


def leaf_diff(new: dict, old: dict, table: dict, label: str) -> dict:
    a, b = _flat(new), _flat(old)
    rows, not_allowed = [], []
    for leaf in sorted(set(a) | set(b)):
        if a.get(leaf, "<absent>") == b.get(leaf, "<absent>"):
            continue
        r = _reason(leaf, table)
        row = {"leaf": leaf, "seed_1": b.get(leaf, "<absent>"), label: a.get(leaf, "<absent>")}
        if r is None:
            not_allowed.append(leaf)
        else:
            row.update(category=r[0], why=r[1])
        rows.append(row)
    for row in rows:
        for k in ("seed_1", label):
            if isinstance(row[k], str) and len(row[k]) > 300:
                row[k] = row[k][:120] + f"... ({len(row[k])} chars)"
    cats: dict = {}
    for row in rows:
        cats[row.get("category", "NOT ALLOWED")] = cats.get(row.get("category", "NOT ALLOWED"), 0) + 1
    return {"leaves_compared": len(set(a) | set(b)), "leaves_differing": len(rows), "by_category": cats,
            "not_allowed": not_allowed, "ok": not not_allowed, "leaves": rows}


def mos_plan(root: Path = C.REPO) -> dict:
    return C.read_json(C.source_path("training_plan", root))


# ---- the second seed ---------------------------------------------------------------------------------------------

def seed2_path() -> Path:
    from stages.depth_merge import plan as PL
    return PL.out_path("mos_q24", C.SEED2_DESIGN)


def seed2(root: Path = C.REPO) -> dict:
    from stages.depth_merge import plan as PL
    return PL.derive("mos_q24", Path(root) / C.source(root)["q24_init_record"], root, design=C.SEED2_DESIGN)


def seed_effects(root: Path = C.REPO) -> dict:
    """What the training seed changes, read from the code and the plans (module docstring)."""
    import inspect
    from aadistill.training import train as TR
    p1, p2 = mos_plan(root)["units"][0], seed2(root)["units"][0]
    src = inspect.getsource(TR.epoch_permutation)
    import torch
    n = int(p1["data"].get("packed_sequences") or 6467) if isinstance(p1.get("data"), dict) else 6467
    first = {s: TR.stream_block_indices(n, s, 0, 8).tolist() if hasattr(TR.stream_block_indices(n, s, 0, 8), "tolist")
             else list(TR.stream_block_indices(n, s, 0, 8)) for s in (int(p1["seed"]), int(p2["seed"]))}
    del torch
    return {"seeded": {"training_data_order": "aadistill.training.train.epoch_permutation: torch.randperm over the "
                                              "packed sequences per epoch, generator seeded seed x 1,000,003 + epoch",
                       "validation_order": "the validation sequences shuffled with seed + 777",
                       "code": src.strip().splitlines()[0]},
            "first_8_sequences_of_epoch_0": {str(k): v for k, v in first.items()},
            "not_seeded_by_it": ["the pack and its own packing shuffle (fixed in the pack: 20261106)",
                                 "the untrained Q24 init (the same bytes)",
                                 "the evaluation's sampling seeds (the decoding protocol's, not the training seed)",
                                 "the coefficient (MOS's frozen 3.8)"],
            "same_pack": p1["data"]["packed_content_sha256"] == p2["data"]["packed_content_sha256"]}


def seed2_diff(root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import compat as CO
    doc = seed2(root)
    d = leaf_diff(doc, mos_plan(root), SEED2_REASONS, "seed_2")
    comp = C.read_json(Path(root) / C.rel(CO.OUT))
    return {"schema": SCHEMA, "what": "Q24 + MOS seed 20260801 (formal) against seed 20260726's frozen plan",
            "seed_1_plan": {"path": C.source(root)["training_plan"],
                            "sha256": C.sha256_file(C.source_path("training_plan", root))},
            "seed_2_plan": {"path": C.rel(seed2_path()), "derived_now": True},
            **d, "seed_effects": seed_effects(root),
            "implementation_difference": {
                "record": C.rel(CO.OUT), "status": comp["status"], "differing_files": comp["differing_files"],
                "seed_1_session": "4126edee: the sealed module_output.py (a2f93d21...)",
                "seed_2_session": "this tree's module_output.py (" + comp["current"]["files_sha256"][CO.MODULE][:8] +
                                  "...): the logical-position layer map and (2026-12-29) the optional excluded_terms "
                                  "key added; without the key the ordinary path computes the sealed implementation's "
                                  "numbers bit for bit on CPU (compat.py). The seed-2 session that ran, "
                                  "moi_train_20261228_193605 (stopped by the maintainer 2026-12-29), ran a09214c4... "
                                  "at its session commit 31361ab3",
                "not_claimed": "that the two seeds' sessions ran byte-identical code beside the seed: they did not"}}


# ---- the hybrid --------------------------------------------------------------------------------------------------

def hybrid_expected_path() -> Path:
    return C.PLANS / "expected" / f"training_plan_{C.hybrid_arm()}.json"


def hybrid_formal_path() -> Path:
    from stages.depth_merge import plan as PL
    return PL.out_path(C.hybrid_arm())


def hybrid_expected(root: Path = C.REPO) -> dict:
    """The expected plan: derived while the coefficient is not frozen; once it is (`depth_merge.plan` then refuses an
    expected derivation), the committed pre-measurement record itself, never rewritten."""
    from stages.depth_merge import plan as PL
    if (Path(root) / C.rel(C.COEFFICIENT)).is_file():
        return C.read_json(Path(root) / C.rel(hybrid_expected_path()))
    return PL.derive(C.hybrid_arm(root), None, root, expected=True)


def hybrid_formal(root: Path = C.REPO) -> dict:
    """The formal plan: refused unless the init is adopted (`inits.record_problems`) and the coefficient frozen and
    standing (`calibration.coefficient_problems`)."""
    from stages.depth_merge import plan as PL
    from stages.multi_operator_initialization import inits as I
    return PL.derive(C.hybrid_arm(root), Path(root) / I.adopted_path(C.hybrid_arm(root)), root)


def hybrid_diff(doc: dict, root: Path = C.REPO) -> dict:
    d = leaf_diff(doc, mos_plan(root), HYBRID_REASONS, "hybrid")
    return {"schema": SCHEMA, "what": f"the hybrid's {'EXPECTED' if doc.get('status') else 'formal'} plan against the "
                                      "completed Q24 + MOS seed 20260726 plan (the comparator)",
            "comparator_plan": {"path": C.source(root)["training_plan"],
                                "sha256": C.sha256_file(C.source_path("training_plan", root))}, **d}


def formal_problems(formal: dict, expected: dict) -> list[str]:
    """A formal hybrid plan differs from its expected plan only in `FORMAL_ONLY` (and fills every one of them)."""
    a, b = _flat(formal), _flat(expected)
    bad = [x for x in sorted(set(a) | set(b)) if a.get(x, "<absent>") != b.get(x, "<absent>")
           and not any(x == f or x.startswith(f + ".") for f in FORMAL_ONLY)]
    if formal.get("status"):
        bad.append("the formal plan carries a status (EXPECTED plans only)")
    return bad


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1) + "\n"


def outputs(root: Path = C.REPO, formal_hybrid: bool = False) -> dict:
    s2 = seed2(root)
    ex = hybrid_expected(root)
    out = {seed2_path(): render(s2), hybrid_expected_path(): render(ex),
           C.RESULTS / "moi_plan_diff_seed2.json": C.dumps(seed2_diff(root)),
           C.RESULTS / "moi_plan_diff_hybrid.json": C.dumps(hybrid_diff(ex, root))}
    if formal_hybrid:
        f = hybrid_formal(root)
        bad = formal_problems(f, ex)
        if bad:
            raise C.MOIError(f"the formal hybrid plan differs from the expected one beyond the init and the "
                             f"coefficient: {bad[:6]}")
        out[hybrid_formal_path()] = render(f)
        out[C.RESULTS / "moi_plan_diff_hybrid.json"] = C.dumps(hybrid_diff(f, root))
        out[C.RESULTS / "moi_plan_formal_vs_expected.json"] = C.dumps(formal_vs_expected(f, ex))
    if (Path(root) / C.rel(C.ROBUST_COEFFICIENT)).is_file():
        r = robust(root)
        diff = robust_diff(r, root)
        if not diff["ok"]:
            raise C.MOIError(f"the robust plan differs from round 1's formal plan beyond the recipe: "
                             f"{diff['not_allowed'][:6]}")
        out[robust_path()] = render(r)
        out[C.RESULTS / "moi_plan_diff_robust.json"] = C.dumps(diff)
    return out


def formal_vs_expected(formal: dict, expected: dict) -> dict:
    """Every leaf the formal hybrid plan differs from its expected plan in (`FORMAL_ONLY`, `formal_problems`)."""
    a, b = _flat(formal), _flat(expected)
    rows = [{"leaf": k, "expected": b.get(k, "<absent>"), "formal": a.get(k, "<absent>")}
            for k in sorted(set(a) | set(b)) if a.get(k, "<absent>") != b.get(k, "<absent>")]
    bad = formal_problems(formal, expected)
    return {"schema": SCHEMA, "what": "the formal hybrid plan against its expected plan (registered before any "
                                      "measurement)", "allowed": list(FORMAL_ONLY), "leaves_compared": len(set(a) | set(b)),
            "leaves_differing": len(rows), "not_allowed": bad, "ok": not bad, "leaves": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("write", "check", "diff"))
    ap.add_argument("--formal-hybrid", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "diff":
        for name, fn in (("seed2", lambda: seed2_diff()), ("hybrid", lambda: hybrid_diff(hybrid_expected()))):
            x = fn()
            print(name, {k: x[k] for k in ("leaves_compared", "leaves_differing", "by_category", "not_allowed", "ok")})
        return 0
    files = outputs(formal_hybrid=a.formal_hybrid or hybrid_formal_path().is_file())
    if a.cmd == "check":
        bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
        print("REFUSED: not the derivation: " + ", ".join(bad) if bad else "every MOI plan and diff is the derivation")
        return 1 if bad else 0
    for p, t in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
