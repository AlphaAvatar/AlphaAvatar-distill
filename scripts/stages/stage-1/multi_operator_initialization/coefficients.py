"""Whether a coefficient stands for an MOI design ($0, dev box): `depth_merge.plan.arm_module_output` asks it for every
plan derived under an MOI design, and the issue asks it again (`launch.train_ready`).

* **The second seed of Q24 + MOS** (``mos_training_design_s20260801.json``) trains at MOS's frozen 3.8, its record
  unchanged (`seed2_problems`). MOS's own check (`module_output_supervision.diagnostic.coefficient_problems`) refuses
  this tree, rightly: a sealed rho is applied only to the computation that measured it, and ``module_output.py`` has
  changed (2026-12-27: the logical-position layer map). This check does not weaken it; it states what holds instead:
  the frozen record and its sealed measurement re-derive under their OWN identity exactly as committed (everything but
  this tree's identity); the tree differs from the sealed identity in the implementation alone, in exactly the files
  the compatibility record names, at exactly the sha256 it names; and that record is EQUAL (`compat.py`: the ordinary
  path computes the registered loss, reduction and gradient bit for bit). The second seed binds the new
  implementation's sha256, never the sealed one's.
* **The hybrid** (``design.json``) trains at its OWN coefficient, measured once on its built untrained init by the
  registered rule (`calibration.coefficient_problems`); none exists until the prep session ran.
"""
from __future__ import annotations

from pathlib import Path

from stages.multi_operator_initialization import common as C


def seed2_problems(root: Path = C.REPO) -> list[str]:
    """Why MOS's frozen coefficient does not fund the second seed under this tree (module docstring)."""
    from stages.multi_operator_initialization import compat as CO
    from stages.module_output_supervision import common as MC
    from stages.module_output_supervision import diagnostic as MG
    bad = []
    d = C.read_json(Path(root) / C.rel(C.SEED2_DESIGN))
    pinned = (d["training"]["coefficient"] or {}).get("record_sha256")
    rec = MC.frozen_coefficient(root)
    if rec is None or rec.get("status") != "FROZEN" or not isinstance(rec.get("weight"), (int, float)):
        return ["MOS's coefficient is not frozen"]
    if C.sha256_file(Path(root) / MC.rel(MC.COEFFICIENT)) != pinned:
        bad.append("MOS's coefficient record is not the bytes the second seed's design pins")
    r1 = Path(root) / MC.rel(MC.RESULTS / MG.R1_RESULT)
    if not r1.is_file() or C.sha256_file(r1) != (rec.get("diagnostic_r1") or {}).get("sha256"):
        bad.append("the committed revised analysis is not the one the frozen coefficient binds")
        return bad
    if C.sha256_file(Path(root) / MC.rel(MC.DESIGN)) != rec.get("design_sha256"):
        bad.append("MOS's design is not the one the coefficient was frozen under")
    try:
        again = MG.revise(root)
    except (MC.MOSError, OSError, KeyError, ValueError) as exc:
        return bad + [f"the sealed measurement no longer re-derives under its own identity: {exc}"]

    def strip(doc: dict) -> dict:
        return {k: v for k, v in doc.items() if k != "tree_identity"}
    if MG.normalized(strip(again)) != MG.normalized(strip(C.read_json(r1))):
        bad.append("the committed revised analysis is not the derivation of the sealed records now (apart from this "
                   "tree's identity)")
    if again["sealed"]["report_status"] != "COMPLETE":
        bad.append("the sealed diagnostic's report is not COMPLETE")
    if any(v != "OK" for v in again["sealed"]["engineering_cases"].values()):
        bad.append("a sealed engineering case is not OK")
    bad += [f"hard check {k} failed" for k, v in again["hard_checks"].items() if v.get("passed") is False]
    if again["open_items"] or again.get("open_item_problems"):
        bad.append("the revision has open items")
    if again["coefficient"].get("value") != rec["weight"] or not again["coefficient"].get("agrees_with_proposal"):
        bad.append(f"the rule gives {again['coefficient'].get('value')}, the record {rec['weight']}")
    if again["tree_identity"]["differing"] not in ([], ["implementation"]):
        bad.append(f"this tree differs from the sealed identity in {again['tree_identity']['differing']}, beyond the "
                   "implementation")
    sealed = again["sealed"]["identity"]["implementation"]["files_sha256"]
    now = MG.expected_identity(root)["implementation"]["files_sha256"]
    diff = sorted(f for f in set(sealed) | set(now) if sealed.get(f) != now.get(f))
    cp = Path(root) / C.rel(CO.OUT)
    comp = C.read_json(cp) if cp.is_file() else {}
    if comp.get("status") != "EQUAL":
        bad.append(f"the compatibility record {C.rel(CO.OUT)} is not EQUAL (compat.py --write)")
    if diff != sorted(comp.get("differing_files") or []):
        bad.append(f"the implementation differs in {diff}; the compatibility record names {comp.get('differing_files')}")
    for f in diff:
        if (comp.get("sealed") or {}).get("files_sha256", {}).get(f) != sealed.get(f) or \
                (comp.get("current") or {}).get("files_sha256", {}).get(f) != now.get(f):
            bad.append(f"{f}: the compatibility record compares other bytes than the sealed and the current ones")
    return bad


def problems(d: dict, arm: str, root: Path = C.REPO) -> list[str]:
    """The standing of the coefficient an MOI design gives ``arm`` (empty when it stands): the design's OWN record
    decides -- the robust recipe's frozen 7.2 (`robust_recipe.coefficient_problems`), the hybrid's round-1 0.019, or
    MOS's 3.8 for the second seed."""
    from stages.multi_operator_initialization import round2 as R2
    if R2.is_arm(arm, root):
        return R2.coefficient_problems(d, arm, root)
    rec = ((d.get("training") or {}).get("coefficient") or {}).get("record")
    if rec == C.rel(C.ROBUST_COEFFICIENT):
        from stages.multi_operator_initialization import robust_recipe as RR
        return RR.coefficient_problems(root, design=d) if arm == C.hybrid_arm(root) else [
            f"{arm} is not the robust recipe's arm"]
    if arm == C.hybrid_arm(root):
        from stages.multi_operator_initialization import calibration as CAL
        return CAL.coefficient_problems(root)
    if arm == C.seed2(root)["name"]:
        return seed2_problems(root)
    return [f"{arm} is not an MOI arm"]
