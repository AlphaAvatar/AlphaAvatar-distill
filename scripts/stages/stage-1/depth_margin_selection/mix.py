#!/usr/bin/env python3
"""v1.1-mix (maintainer 2026-12-08): per deletion run of R's 36 -> 16 mapping, Keep / Alpha / Delta chosen by R's
response preference margin J -- the segments, the candidates' arithmetic, the rule and the student's layout ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/mix.py

Registered in ``configs/stages/stage-1/depth_margin_selection/mix_design.json`` before any measurement. The base is
the Stage 1 depth baseline's init (`baseline.initialization`: R's kept layers, read from its init record). The
segments are the core's groups (`layer_merge.groups_from_kept_blocks(36, kept, separate_run_min=3)`) that are not a
lone kept block: a run of 1-2 removed blocks is ABSORBED into the kept block before it (one group, anchor that kept
block, the merge written at its place); a run of 3 or more is SEPARATE (the run alone, anchor its first block; a merge
is ONE new block right after the kept block before the run, which stays as it is).

The student is executed on the teacher: every teacher block that is not one of the student's SLOTS is bypassed. The
slots are R's kept blocks, plus a separate run's first block when a merge is chosen there; a slot holds the teacher's
block or the chosen merge. `slots` is therefore the student's layer list in order, and `frozen_mapping.keep_blocks`
over it rebuilds the same student as a standalone model.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection.common import DMSError, sha256_file  # noqa: E402

DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/mix_design.json"
ARM = "depth_margin_mix"
KIND = "dms_mix_select"
CANDIDATES = ("Keep", "Alpha", "Delta")          #: also the tie order
N_ROOT = 36
SEPARATE_RUN_MIN = 3


class MixError(DMSError):
    pass


def design() -> dict:
    return json.loads(DESIGN.read_text())


def base(root: Path = REPO) -> dict:
    """R's untrained init as the depth baseline resolves it, checked against the design's pins."""
    from stages.depth_margin_selection import baseline as B
    d = design()
    b = d["base"]
    for k in ("baseline_record", "init_record"):
        if sha256_file(Path(root) / b[k]["path"]) != b[k]["sha256"]:
            raise MixError(f"{b[k]['path']} is not the bytes the mix design binds")
    ini = B.initialization(root)
    if (ini["model_safetensors_sha256"], ini["artifact_digest"]) != (b["model_safetensors_sha256"],
                                                                     b["artifact_digest"]):
        raise MixError("the depth baseline's init is not the one the mix design starts from")
    return ini


# ---- the segments --------------------------------------------------------------------------------------------------

def segments(kept: list[int]) -> list[dict]:
    """The processed segments in teacher order: each run of removed blocks and how a merge would place it."""
    from aadistill.initialization.planning.layer_merge import groups_from_kept_blocks
    out = []
    for g in groups_from_kept_blocks(N_ROOT, list(kept), separate_run_min=SEPARATE_RUN_MIN):
        if g["kind"] == "kept":
            continue
        group = tuple(int(x) for x in g["layers"])
        kind = g["kind"]
        removed = group[1:] if kind == "absorbed" else group
        out.append({"k": len(out), "kind": kind, "group": group, "anchor": int(g["anchor"]), "slot": group[0],
                    "kept_before": group[0] if kind == "absorbed" else group[0] - 1, "removed": removed,
                    "removed_1_based": [r + 1 for r in removed], "length": len(removed)})
    return out


def segment_problems(segs: list[dict], d: dict | None = None) -> list[str]:
    """The segments against the design's registered table and its two named checks (1-based teacher layers)."""
    exp = (d or design())["segments"]["expected"]
    bad = []
    got = [list(s["group"]) for s in segs]
    if got != exp["processed_in_order_0_based"]:
        bad.append(f"the segments are {got}, the design registers {exp['processed_in_order_0_based']}")
    if [s["kind"] for s in segs] != exp["kinds"]:
        bad.append(f"the kinds are {[s['kind'] for s in segs]}, the design registers {exp['kinds']}")
    by = {}
    for s in segs:
        by[str(s["length"])] = by.get(str(s["length"]), 0) + 1
    if len(segs) != exp["segments"] or by != exp["by_removed_length"]:
        bad.append(f"{len(segs)} segments by removed length {by}, the design registers {exp['segments']} / "
                   f"{exp['by_removed_length']}")
    last = next((s for s in segs if s["removed_1_based"] == [35, 36]), None)
    if last is None or last["kind"] != "absorbed" or [x + 1 for x in last["group"]] != [34, 35, 36]:
        bad.append("teacher layers 35-36 (1-based) are not absorbed with 34 into one block")
    run = next((s for s in segs if s["removed_1_based"] == list(range(26, 34))), None)
    if run is None or run["kind"] != "separate" or run["kept_before"] + 1 != 25 or run["slot"] + 1 != 26:
        bad.append("teacher layers 26-33 (1-based) are not one separate run after 25 anchored at 26")
    return bad


# ---- the student ---------------------------------------------------------------------------------------------------

def slots(segs: list[dict], choices: dict[int, str], kept: list[int]) -> list[int]:
    """The student's layers in order, as teacher block positions (module docstring)."""
    extra = [s["slot"] for s in segs if s["kind"] == "separate" and choices.get(s["k"], "Keep") != "Keep"]
    return sorted(set(int(k) for k in kept) | set(extra))


def skip_set(segs: list[dict], choices: dict[int, str], kept: list[int]) -> frozenset:
    """The teacher blocks the student does not run (bypassed while it is scored on the teacher)."""
    return frozenset(set(range(N_ROOT)) - set(slots(segs, choices, kept)))


def mapping(segs: list[dict], choices: dict[int, str], kept: list[int]) -> list[dict]:
    """Student layer -> what it holds: a teacher block, or a chosen merge of a group (0- and 1-based)."""
    by_slot = {s["slot"]: s for s in segs}
    rows = []
    for i, slot in enumerate(slots(segs, choices, kept)):
        s = by_slot.get(slot)
        c = choices.get(s["k"], "Keep") if s else "Keep"
        if s is None or c == "Keep":
            rows.append({"student_layer": i, "slot": slot, "teacher_layers_1_based": [slot + 1],
                         "holds": f"teacher block {slot + 1} (1-based), unchanged"})
        else:
            rows.append({"student_layer": i, "slot": slot, "teacher_layers_1_based": [x + 1 for x in s["group"]],
                         "holds": f"{c} of teacher blocks {s['group'][0] + 1}-{s['group'][-1] + 1} (1-based), "
                                  f"anchor {s['anchor'] + 1}", "candidate": c, "segment": s["k"]})
    return rows


# ---- the candidates' arithmetic and the rule ---------------------------------------------------------------------

def delta_tensors(block_tensors: list[dict]) -> dict:
    """theta_anchor + sum_{i != anchor} (theta_i - theta_anchor) per role, float64 (V1-mix's `delta_tensors`, given
    the group's ORIGINAL teacher tensors in group order, the anchor first)."""
    import torch
    t = [{k: v.detach().cpu().to(torch.float64) for k, v in b.items()} for b in block_tensors]
    return {k: t[0][k] + sum((x[k] - t[0][k] for x in t[1:]), start=torch.zeros_like(t[0][k])) for k in t[0]}


def decide(j: dict[str, float], tolerance: float = 0.0) -> str:
    """The highest J; within ``tolerance`` of it (exact equality at 0) the earlier of Keep, Alpha, Delta. A non-finite
    J is refused: it is never compared, so never chosen (a +inf J would otherwise win)."""
    bad = [c for c in CANDIDATES if not math.isfinite(float(j[c]))]
    if bad:
        raise MixError(f"J of {bad} is not finite ({ {c: j[c] for c in bad} }): a non-finite reading is never chosen")
    best = max(float(j[c]) for c in CANDIDATES)
    return next(c for c in CANDIDATES if float(j[c]) >= best - float(tolerance))


def tolerance(d: dict | None = None) -> float:
    t = (d or design())["selection"]["tolerance"]
    if not t.get("registered_before_any_candidate_is_read"):
        raise MixError("the tolerance was not registered before the candidates are read")
    return float(t["value"])


# ---- the consistency bounds (registered 2026-12-08, before any formal measurement; never part of a choice) -----------

READING_KEYS = ("J", "P", "Q", "A")


def consistency(d: dict | None = None) -> dict:
    """The registered bounds (`mix_design.json :: consistency`): ``cross_execution_abs`` for the same student scored
    by two executions, ``decomposition_rel`` for |J - (P - Q)| within one forward. Refused unless registered before
    the formal measurement."""
    c = (d or design()).get("consistency") or {}
    if not c.get("registered_before_any_formal_measurement"):
        raise MixError("the consistency bounds were not registered before the formal measurement")
    return {"cross_execution_abs": float(c["cross_execution"]["tolerance_abs"]),
            "decomposition_rel": float(c["readings"]["decomposition"]["bound_rel"])}


def reading_problems(r: dict, rel: float) -> list[str]:
    """One formal reading -> why it is invalid (empty: valid). J, P, Q and A (the sum of |terms|, which bounds the
    float64 rounding of the three sums) must be finite, and |J - (P - Q)| <= rel * A."""
    bad = []
    for k in READING_KEYS:
        v = r.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            bad.append(f"{k} = {v!r} is not finite")
    if bad:
        return bad
    gap = abs(float(r["J"]) - (float(r["P"]) - float(r["Q"])))
    if gap > float(rel) * float(r["A"]):
        bad.append(f"|J - (P - Q)| = {gap!r} exceeds {float(rel)!r} x A = {float(rel) * float(r['A'])!r}")
    return bad


def agreement(name: str, a: float, b: float, tol: float) -> dict:
    """One cross-execution comparison of the same student's J: both readings, |a - b|, the bound and the verdict
    (derived here from the numbers; a non-finite side is never within)."""
    a, b = float(a), float(b)
    finite = math.isfinite(a) and math.isfinite(b)
    diff = abs(a - b) if finite else float("inf")
    return {"name": name, "a": a, "b": b, "abs_diff": diff, "tolerance_abs": float(tol),
            "within": bool(finite and diff <= float(tol))}


def tensor_digests(tensors: dict) -> dict[str, str]:
    """role -> sha256 of (dtype, shape, raw bytes) (`frozen_mapping.tensor_sha256`)."""
    from aadistill.initialization.planning import frozen_mapping as FM
    return {k: FM.tensor_sha256(v) for k, v in sorted(tensors.items())}


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def increments(j_r: float, steps: list[dict]) -> dict:
    """Each segment's chosen increment over its J_Keep, their sum, and the last chosen J against J(R) + that sum."""
    inc = [float(s["J"][s["choice"]]) - float(s["J"]["Keep"]) for s in steps]
    chained = [float(steps[i]["J"]["Keep"]) - float(steps[i - 1]["J"][steps[i - 1]["choice"]])
               for i in range(1, len(steps))]
    last = float(steps[-1]["J"][steps[-1]["choice"]]) if steps else float(j_r)
    return {"per_segment": inc, "sum": sum(inc), "last_chosen_J": last, "J_R": float(j_r),
            "last_minus_J_R": last - float(j_r), "sum_minus_(last_minus_J_R)": sum(inc) - (last - float(j_r)),
            "keep_rereads_minus_previous_choice": chained}


# ---- the selected init as a training input (maintainer 2026-12-09: v1.1-mix's single-seed recovery) ---------------

INIT_SCHEMA = "aadistill.stage1.depth_margin_mix.init/v1"     #: what `mix_driver.put_init` writes


def record_problems(rec: dict, root: Path = REPO) -> list[str]:
    """Why the v1.1-mix init record may not be trained from (empty when it may): v1.1-mix's COMPLETE record, built
    from R's untrained init under the mix design's bytes; its slots and mapping the ones its choices give over R's
    kept layers (`slots`, `mapping`, re-derived); the root teacher the experiment's; the weights durable on the relay
    with the recorded hashes and a verified hand-off. What `depth_merge.plan.init_problems` asks of this arm's record
    (through `inits.record_problems`)."""
    from stages.depth_margin_selection.common import design as dms_design
    d, bad = design(), []
    if rec.get("schema") != INIT_SCHEMA:
        bad.append(f"not a v1.1-mix init record ({rec.get('schema')!r})")
    if rec.get("status") != "COMPLETE":
        bad.append(f"the init record is {rec.get('status')!r}, not COMPLETE")
    if rec.get("arm") != ARM:
        bad.append(f"the init record is {rec.get('arm')!r}'s, not {ARM}'s")
    mx, ck = rec.get("mix") or {}, rec.get("checkpoint") or {}
    if mx.get("base_init_sha256") != d["base"]["model_safetensors_sha256"]:
        bad.append("the init was not built from R's untrained init")
    if mx.get("design_sha256") != sha256_file(Path(root) / DESIGN.relative_to(REPO)):
        bad.append("the init was not selected under the mix design's bytes")
    kept = base(root)["kept_layers"]
    segs = segments(kept)
    try:
        choices = {int(k): str(v) for k, v in (mx.get("choices") or {}).items()}
    except (TypeError, ValueError):
        choices = {}
    if sorted(choices) != [s["k"] for s in segs] or any(v not in CANDIDATES for v in choices.values()):
        bad.append(f"the choices {mx.get('choices')} are not one of {list(CANDIDATES)} per segment")
    else:
        if list(mx.get("slots") or []) != slots(segs, choices, kept) or list(ck.get("slots") or []) != list(
                mx.get("slots") or []):
            bad.append("the init's slots are not the ones its choices give over R's kept layers")
        if (mx.get("mapping") or []) != mapping(segs, choices, kept):
            bad.append("the init's mapping is not the one its choices give over R's kept layers")
    rt = rec.get("root_teacher") or {}
    t = dms_design()["teacher"]
    if (rt.get("root_teacher_id"), rt.get("root_teacher_sha256")) != (t["root_teacher_id"], t["root_teacher_sha256"]):
        bad.append("the init names another root teacher")
    files = ck.get("files_sha256") or {}
    if not files.get("model.safetensors") or not ck.get("artifact_digest"):
        bad.append("the init's weights carry no sha256 or artifact digest")
    r = (rec.get("relay") or {}).get("init") or {}
    if r.get("verified") is not True or r.get("files_sha256") != {f"init/{n}": x for n, x in files.items()}:
        bad.append("the init's relay copy is not verified with the recorded hashes")
    if (r.get("handoff") or {}).get("verified") is not True:
        bad.append("the init's relay handoff is not verified")
    return bad


def main() -> int:
    ini = base()
    segs = segments(ini["kept_layers"])
    print(json.dumps({"kept": ini["kept_layers"], "segments": [{k: s[k] for k in ("k", "kind", "group", "removed_1_based")}
                                                                for s in segs],
                      "problems": segment_problems(segs),
                      "all_keep_layers": len(slots(segs, {}, ini["kept_layers"])),
                      "separate_merge_layers": len(slots(segs, {s["k"]: "Alpha" for s in segs},
                                                         ini["kept_layers"]))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
