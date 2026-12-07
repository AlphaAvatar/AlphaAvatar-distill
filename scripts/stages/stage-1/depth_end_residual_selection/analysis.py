"""The registered comparisons of depth_end_residual_selection (after its training session; nothing to read now).

    F - D  (end-of-stack absolute residual selection minus the KL selection)
    F - G  (minus depth_margin_selection's signed-gradient selection)
    F - R  (minus depth_margin_selection's real-margin selection)
    F - E  (minus depth_residual_selection's local window residual selection)

Each, in thinking mode (primary) and non-thinking mode, on the 570-item static fluid formal core: the paired per-item
difference at the one training seed 20260726 and the percentile 95% group-bootstrap interval over the registered
independence groups (`depth_margin_selection.analysis.compare`'s statistic, as depth_residual_selection's). Descriptive:
one seed, no test, no winner rule, no composite score, no promotion threshold, no automatic second seed (AGENTS.md
4.3). D, G, R and E are never retrained or re-evaluated here: their sets are read from their own secured evidence, and
D must be the registered control (`depth_merge.analysis.control_problems`). The margin arms read derived responses
during their selection (disclosed with every comparison against them).

F - E changes two things at once -- where the change is measured (the end of the stack vs a local window) and whether
it is divided by a reference energy (no vs yes) -- so a difference is not attributable to either alone.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from stages.depth_end_residual_selection.common import ARM, CONTROL, DMS_GRAD, DMS_REAL, DRS_ARM, DERSError, design

SCHEMA = "aadistill.stage1.depth_end_residual_selection.comparisons/v1"
MODES = ("H-T", "H-N")
CONDITIONS = {"F": ARM, "D": CONTROL, "G": DMS_GRAD, "R": DMS_REAL, "E": DRS_ARM}
PAIRS = {"F-D": ("F", "D"), "F-G": ("F", "G"), "F-R": ("F", "R"), "F-E": ("F", "E")}
NOTES = {"F-G": "G's selection read depth_margin_selection's derived preference responses; F's read none",
         "F-R": "R's selection read depth_margin_selection's derived preference responses; F's read none",
         "F-E": "measurement position (end of stack vs local window) and normalisation (none vs the window's reference "
                "energy) both change: not attributable to either alone"}


def compare(y: dict[str, dict[str, dict]], groups: dict[str, list[str]], seed: int) -> dict:
    """``y[mode][condition] = {item: 0/1}`` -> per mode: each condition's accuracy and the paired differences (a
    comparison is computed only when both conditions cover every registered item)."""
    from stages.single_operator_budget import analysis as SA
    items = [i for v in groups.values() for i in v]
    out = {}
    for m in MODES:
        ym = y.get(m) or {}
        covered = {c: ym.get(c) is not None and all(i in ym[c] for i in items) for c in CONDITIONS}
        row = {"accuracy_pct": {c: (round(100 * sum(int(ym[c][i]) for i in items) / len(items), 2) if covered[c]
                                    else None) for c in CONDITIONS}, "covered": covered}
        for cid, (a, b) in PAIRS.items():
            if covered[a] and covered[b]:
                r = SA._paired({seed: ym[a]}, {seed: ym[b]}, groups, [seed])
                row[cid] = {"estimate_pp": round(100 * r["delta"], 2),
                            "ci95_pp": [round(100 * x, 2) for x in r["effect_interval"]["ci95_percentile"]],
                            "n_items": r["n_paired_records"]}
            else:
                row[cid] = {"status": "not_computed", "why": f"{a} or {b} does not cover the {len(items)} items"}
            if cid in NOTES:
                row[cid]["note"] = NOTES[cid]
        out[m] = row
    return out


#: what binds a read directory to its condition's committed evidence (byte for byte)
BOUND_FILES = ("final.json", "evaluation_thinking/formal_report.json", "evaluation_thinking/completion.json",
               "evaluation_non_thinking/formal_report.json", "evaluation_non_thinking/completion.json")


def f_registration(root: Path | None = None) -> dict:
    """F's own completed training: the one committed training run of this experiment whose evidence holds the unit's
    final (its evidence directory and the final's sha256). Refused when none or more than one distinct final exists."""
    from stages.depth_end_residual_selection.common import LOGS, REPO
    root = Path(root or REPO)
    unit = f"{ARM}-s{int(design()['training']['seed'])}"
    hits = {}
    for run in sorted((root / LOGS.relative_to(REPO) / "runs").glob("ders_train_*")):
        fp = run / "evidence" / unit / "final.json"
        if fp.is_file():
            sha = (__import__("json").loads(fp.read_text()).get("files_sha256") or {}).get("model.safetensors")
            if sha:
                hits.setdefault(sha, []).append(run)
    if len(hits) != 1:
        raise DERSError(f"F needs exactly one completed final among its committed training runs, found {len(hits)}")
    sha, runs = next(iter(hits.items()))
    return {"final_sha256": sha, "evidence_dir": runs[-1] / "evidence" / unit, "training_run": runs[-1].name}


def registered_condition(c: str) -> dict:
    """Condition ``c``'s arm, its registered final and its committed evidence directory: D, G, R and E from this
    design's arms (the finals their reports measured); F from its own completed training (`f_registration`)."""
    from stages.depth_end_residual_selection import reuse as RU
    from stages.depth_end_residual_selection.common import REPO
    if c == "F":
        r = f_registration()
        return {"arm": ARM, **r}
    reg = RU.registered({v: k for k, v in RU.LABEL.items()}[c])
    return {"arm": CONDITIONS[c], "final_sha256": reg["final_sha256"], "evidence_dir": reg["evidence_dir"],
            "training_run": reg["training_run"], "root": REPO}


def _sha(p: Path) -> str:
    from stages.depth_end_residual_selection.common import sha256_file
    return sha256_file(p)


def condition_check(c: str, out: Path, arm: str, seed: int, want_final: str, evidence_dir: Path,
                    design: str | Path | None = None) -> dict:
    """Whether the directory ``out`` the analysis reads for condition ``c`` IS that condition's registered result
    (``design``: a registered extra training design the unit was trained under, `depth_merge.common.EXTRA_DESIGNS`):
    the unit's final complete and the registered one (``want_final``), both modes' sets complete and generated from it
    (their binding), and the committed evidence files byte-identical to the ones in ``out``. Returns the check with
    each set's per-unit generation sha256 (what `generations_problems` re-reads after the scoring) and its problems."""
    import json
    from stages.depth_merge import analysis as DA
    from stages.depth_merge import common as DC
    from stages.single_operator_budget import common as SC
    from stages.single_operator_budget import completion as CP
    unit = f"{arm}-s{int(seed)}"
    before = SC.bind(**{k.lower(): v for k, v in SC.SOB1_FILES.items() if k in ("DESIGN", "LOGS")}) \
        if arm == DC.SOB1_DEPTH else DC.bind_for(arm, design)
    try:
        plan = None
        if arm != DC.SOB1_DEPTH:
            from stages.depth_merge import plan as PL
            plan = json.loads(PL.out_path(arm, design).read_text())
        ses = CP.session(Path(out), arm, plan=plan)
        fin = ses["finals"].get(unit) or {"problems": ["absent"]}
        rec = {"condition": c, "out": str(out), "unit": unit, "final_problems": fin.get("problems") or [],
               "final_sha256": fin.get("model_safetensors_sha256"), "registered_final_sha256": want_final, "modes": {}}
        target = f"{arm}_s{int(seed)}"
        for m in MODES:
            row = ses["sets"].get(f"{target}/{m}") or {}
            d = CP.ev_dir(Path(out), target, m)
            full = CP.check(d, target, m, Path(out)) if d.is_dir() else {"complete": False, "units": {}}
            rec["modes"][m] = {"complete": bool(row.get("complete")) and bool(full.get("complete")),
                               "dir": str(d),
                               "weights_sha256": ((row.get("binding") or {}).get("weights_sha256") or {}).get(
                                   "model.safetensors"),
                               "generations_sha256": {k: u.get("generations_sha256")
                                                      for k, u in (full.get("units") or {}).items()}}
    finally:
        SC.restore(before)
    bad = []
    if rec["final_problems"]:
        bad.append(f"{c}: the final in {out} is not complete: {rec['final_problems'][:2]}")
    if rec["final_sha256"] != want_final:
        bad.append(f"{c}: the final read ({str(rec['final_sha256'])[:12]}) is not the registered {want_final[:12]}")
    dirs = DC.read_json(DC.DESIGN)["evaluation"]["protocol"]["modes"]
    for m, v in rec["modes"].items():
        if not v["complete"]:
            bad.append(f"{c}: the {m} set in {out} is not complete")
        if v["weights_sha256"] != want_final:
            bad.append(f"{c}: the {m} set is bound to {str(v['weights_sha256'])[:12]}, not {want_final[:12]}")
        if Path(v["dir"]) != Path(out) / unit / dirs[m]["dir"]:
            bad.append(f"{c}: the {m} set checked ({v['dir']}) is not the directory the analysis reads")
        if not v["generations_sha256"] or any(x is None for x in v["generations_sha256"].values()):
            bad.append(f"{c}: the {m} set's generation files were not all hashed by the check")
    for f in BOUND_FILES:
        a, b = Path(evidence_dir) / f, Path(out) / unit / f
        if not a.is_file() or not b.is_file() or _sha(a) != _sha(b):
            bad.append(f"{c}: {f} in {out} is not the committed evidence's ({evidence_dir})")
    rec["problems"] = bad
    return rec


def generations_problems(c: str, rec: dict) -> list[str]:
    """Whether the generation files the scoring just read are the ones the completeness check hashed."""
    bad = []
    for m, v in rec["modes"].items():
        g = Path(v["dir"]) / "generations"
        for key, sha in v["generations_sha256"].items():
            f = g / f"{key}.jsonl"
            if sha is None or not f.is_file() or _sha(f) != sha:
                bad.append(f"{c}: {m} {key}.jsonl read is not the file the completeness check hashed")
    return bad


def run(outs: dict[str, Path], reuse: dict | None = None) -> dict:
    """``outs[cond]``: each condition's secured ``store/out`` (F this experiment's training session; D SOB1's; G and R
    depth_margin_selection's; E depth_residual_selection's). Every condition read must be its registered result
    (`condition_check`): its final complete and the one registered -- D, G, R and E the finals this design names, F
    the final its own completed training produced --, both modes complete and bound to it, the committed evidence
    byte-identical to the files read, and every generation file the scoring reads the one the check hashed
    (`generations_problems`). D is also the registered control (`depth_merge.analysis.control_problems`).

    ``reuse``: a verified reuse record (`reuse.record`): F's initialization is a condition's, tensor for tensor, under
    the same protocol and seed, so F has no training unit of its own -- its sets ARE that condition's (read from that
    condition's directory, which must be that condition's registered result) and the comparison with it is reported
    as identical by reuse, never computed as if it were an independent training."""
    from stages.depth_merge import analysis as DA
    from stages.depth_merge import common as DC
    from stages.teacher_parent_initialization import analysis as TA
    seed = int(design()["training"]["seed"])
    primary = TA.registered_items(DC.design())
    groups = TA.independence_groups(primary, DC.design())
    source = None
    if reuse is not None:
        from stages.depth_end_residual_selection import reuse as RU
        probs = RU.record_problems(reuse)
        if probs:
            raise DERSError(f"the reuse record does not hold: {probs}")
        source = RU.LABEL[reuse["reuses"]]
    regs = {c: registered_condition(c) for c in CONDITIONS if not (c == "F" and source)}
    if source:
        regs["F"] = {**regs[source], "arm": CONDITIONS[source]}
        if regs["F"]["final_sha256"] != reuse["checkpoint"]["final_sha256"]:
            raise DERSError("the reuse record's final is not the reused condition's registered final")
    read = {c: (outs[source] if (c == "F" and source) else outs[c], regs[c]["arm"]) for c in CONDITIONS}
    checks, bad = {}, []
    for c, (out, arm) in read.items():
        checks[c] = condition_check(c, out, arm, seed, regs[c]["final_sha256"], regs[c]["evidence_dir"])
        bad += checks[c]["problems"]
    bad += DA.control_problems("D", DA.unit_sets_complete(read["D"][0], CONTROL, seed))
    if bad:
        raise DERSError(f"a condition read is not its registered result: {bad[:6]}")
    y, digests, terms = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for c, (out, arm) in read.items():
            yc, dc, tc = DA.read_arm(out, arm, [seed], primary, Path(tmp) / c)
            digests.update(dc)
            terms.update(tc)
            for m in MODES:
                if seed in (yc.get(m) or {}):
                    y.setdefault(m, {})[c] = yc[m][seed]
    after = [b for c in read for b in generations_problems(c, checks[c])]
    if after:
        raise DERSError(f"the files scored are not the files checked: {after[:6]}")
    modes = compare(y, groups, seed)
    if source:
        for m in MODES:
            modes[m][f"F-{source}"] = {"status": "identical_by_reuse",
                                       "why": f"F reuses {reuse['reuses']}: the same weights, not an independent run"}
    return {"schema": SCHEMA, "seed": seed, "conditions": CONDITIONS, "comparisons": list(PAIRS),
            "reuse": None if not source else {"F_reuses": reuse["reuses"], "statement": reuse["statement"],
                                              "evidence": reuse["evidence"]},
            "n_items": len(primary), "n_groups": len(groups), "modes": modes,
            "read": {c: {"out": str(read[c][0]), "arm": read[c][1], "final_sha256": checks[c]["final_sha256"],
                         "evidence_dir": str(regs[c]["evidence_dir"])} for c in read},
            "scored_digests": digests, "terminations": terms,
            "no_decision_rule": "no winner rule, composite score, promotion threshold or automatic second seed: the "
                                "maintainer chooses which method trains a second seed",
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "measures": "item and group sampling with each checkpoint fixed (one training seed), not training randomness"}
