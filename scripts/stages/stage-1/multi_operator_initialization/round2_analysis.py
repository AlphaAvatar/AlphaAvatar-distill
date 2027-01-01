#!/usr/bin/env python3
"""MOI round 2's registered analysis ($0, dev box): the three pairs of ``round2.json :: comparisons`` under SOB1's
three-pair rule, both modes, from each arm's sealed sets.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_analysis.py \\
        run --evidence <arm>=<secured out dir> [x3] [--write]

The rule is `single_operator_budget.analysis.decide` with the three registered pairs (m = 3 always): Family 1 the
thinking-mode pairs, Holm; Family 2 the non-thinking pairs, Holm, tested only if family 1 rejects all three; a mode
formal only when every arm covers all 570 items; verdicts never read as equivalence. The statistic, test (group
sign-flip, B = 100,000, default_rng(20261119)) and interval (group bootstrap, 10,000, default_rng(20261120)) are
TPI1's over the 558 independence groups. Each set is read by FAA's reader (`ffn_attention_allocation.analysis`), the
three arms' protocol digests must agree, and the descriptive readings (axes, interactive episodes, the whole
eval-set-1, terminations, generated tokens) are reported per arm beside the decision.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_analysis/v1"
RESULT = C.RESULTS / "moi_round2_analysis.json"


def _r(rnd=None):
    from stages.multi_operator_initialization import rounds as RR
    return rnd if rnd is not None else RR.ROUND2


def result_path(rnd=None) -> Path:
    return C.RESULTS / f"moi_round{_r(rnd).n}_analysis.json"


class AnalysisError(RuntimeError):
    pass


def registered(root: Path = C.REPO, rnd=None) -> dict:
    """The pairs (arm names, in registered order), the seed and one arm's design (the three designs share the
    analysis block verbatim: checked)."""
    from stages.multi_operator_initialization import round2 as R2
    names = R2.arm_names(root, _r(rnd))
    designs = {a: C.read_json(Path(root) / C.rel(R2.design_path(a))) for a in names}
    blocks = {json.dumps(d["analysis"], sort_keys=True) for d in designs.values()}
    if len(blocks) != 1:
        raise AnalysisError(f"the three round-{_r(rnd).n} designs register different analyses")
    d = designs[names[0]]
    pairs = [tuple(p) for p in d["analysis"]["comparisons"]]
    if len(pairs) != 3 or sorted({a for p in pairs for a in p}) != sorted(names):
        raise AnalysisError(f"the registered pairs {pairs} are not three pairs over the three arms")
    seeds = {int(s) for x in designs.values() for a in x["arms"].values() for s in a["seeds"]}
    if len(seeds) != 1:
        raise AnalysisError(f"the arms register seeds {sorted(seeds)}; round {_r(rnd).n} reads one")
    return {"pairs": pairs, "seed": seeds.pop(), "design": d, "arms": names}


def decide_from(y: dict, reg: dict, groups: dict) -> dict:
    """The registered decision on per-item correctness ``y[arm][mode][seed][item]``."""
    from stages.single_operator_budget import analysis as SA
    return SA.decide(y, reg["pairs"], groups, [reg["seed"]])


def run(evidence: dict[str, Path], root: Path = C.REPO, tmp: Path | None = None, rnd=None) -> dict:
    from stages.ffn_attention_allocation import analysis as FA
    from stages.multi_operator_initialization import analysis as A
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    reg = registered(root, rnd)
    d = reg["design"]
    if sorted(evidence) != sorted(reg["arms"]):
        raise AnalysisError(f"evidence for {sorted(evidence)}; the round's arms are {sorted(reg['arms'])}")
    primary = TA.registered_items(d)
    groups = TA.independence_groups(primary, d)
    modes = {m: v["dir"] for m, v in d["evaluation"]["protocol"]["modes"].items()}
    owned = tempfile.TemporaryDirectory(prefix="moi_r2_analysis_") if tmp is None else None
    tmp = Path(owned.name) if owned else Path(tmp)
    try:
        y, desc, items = {}, {}, FA.eval_items()
        for mode, sub in modes.items():
            dirs = {a: FA.find_set(Path(evidence[a]), f"{a}-s{reg['seed']}", sub) for a in reg["arms"]}
            dig = {a: A._complete_digest(gd) for a, gd in dirs.items()}
            if len(set(dig.values())) != 1:
                raise AnalysisError(f"{mode}: the arms' sets were generated under different protocols: {dig}")
            for a, gd in dirs.items():
                r = FA.read_set(gd, primary, tmp / f"{a}_{mode}")
                y.setdefault(a, {}).setdefault(mode, {})[reg["seed"]] = r["static"]
                desc.setdefault(mode, {})[a] = {
                    "label": r["label"], "generations": str(gd), "protocol_digest": dig[a],
                    "static_core": {"n": len(r["static"]), "correct": sum(r["static"].values()),
                                    "accuracy_pct": SA._pp(sum(r["static"].values()) / len(primary))},
                    "by_axis": TA.by_axis(None, r["static_rows"]),
                    "interactive_episodes": {"n": len(r["interactive"]), "correct": sum(r["interactive"].values())},
                    "eval_set_1": FA.full_set(gd, tmp / f"{a}_{mode}_full", items),
                    "terminations": r["terminations"], "generated_tokens": FA.generated_tokens(Path(gd), primary)}
        return {"schema": SCHEMA, "computed_utc": C.utc(), "arms": reg["arms"], "pairs": [list(p) for p in reg["pairs"]],
                "seed": reg["seed"], "n_items": len(primary), "n_groups": len(groups),
                "decision": decide_from(y, reg, groups), "descriptive": desc,
                "scope": d["analysis"]["scope"], "authorizes": "nothing"}
    finally:
        if owned:
            owned.cleanup()


def _rows(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def training(unit: Path, arm: str, steps: list[dict], root: Path = C.REPO) -> dict:
    """The run's training scale from its terminal state, never from the last periodic row (the trainer logs every
    10th step; the 9,701st has no row): the exact exposure (`shared.training_exposure`) on the run's frozen pack,
    beside the step time, which IS a sample -- the logged rows' own ``step_once`` seconds -- and the run's wall
    clock per step (the trainer's ``t_start`` to ``run_end``: every step, validation, save point and gradient monitor).
    Training FLOPs = the exact executed positions x the structure record's per-token rule: an estimate."""
    from shared import training_exposure as TX
    ex = TX.from_train_dir(unit / "train", root)
    if {r.get("truncate_padding") for r in steps} != {ex["check"]["truncate_padding"]}:
        raise AnalysisError(f"{arm}: the logged rows' truncate_padding is not the config's")
    secs = [r["seconds"] for r in steps if r.get("seconds")]
    end = ex["terminal"]
    return {"steps": end["optimizer_steps"], "exposure": ex,
            "step_seconds_sampled": {"mean": round(sum(secs) / len(secs), 4) if secs else None, "rows": len(secs),
                                     "of_steps": end["optimizer_steps"],
                                     "note": "a sample: the logged rows' own step seconds (every 10th step, the "
                                             "optimizer step alone), not the exact mean of every step"},
            "run_seconds_per_step": round(end["run_seconds"] / end["optimizer_steps"], 4),
            "run_seconds": end["run_seconds"]}


def layer_map(arm: str, root: Path = C.REPO) -> list[int]:
    """The arm's ``layer_to_block`` from its adopted init record (identity when the arm shares no block)."""
    from stages.multi_operator_initialization import round2 as R2
    rec = C.read_json(Path(root) / C.rel(R2.adopted_path(arm)))
    m = (rec.get("execution") or {}).get("layer_to_block")
    if m is None:
        #: the arm's own round's structure (its name names the round)
        m = list(range(int(R2.arm_entry(arm, root)["geometry"]["num_hidden_layers"])))
    return [int(b) for b in m]


#: the first logical positions, where the earlier rounds' persistent FFN outliers sat (round 2: FFN 1-5, 7)
EARLY_POSITIONS = 8


def _spread(vals: list[float]) -> dict:
    import statistics
    v = sorted(float(x) for x in vals)
    return {"median": round(statistics.median(v), 4), "min": round(v[0], 4), "max": round(v[-1], 4)}


def init_errors(root: Path = C.REPO, rnd=None) -> dict:
    """DESCRIPTIVE reading of each candidate's initialization error from its round's ADOPTED calibration
    (``results/moi_round<n>_calibration.json``: the eight registered batches' full-term records): per point (attention,
    FFN) and logical position the mean relative module-output error, where the errors sit (the first
    `EARLY_POSITIONS` positions against the rest), the persistent set with each position's trigger count, the full and
    robust gradient ratios and the lambda; for an arm that runs a block twice, each shared block's first and second
    execution, whether each stays under direct MOS supervision, and the error at logical position 7. Nothing here
    changes a structure, a calibration or a promotion rule: the ratios compare different teacher layers and inputs."""
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_calibration as RC
    rnd = _r(rnd)
    cal = C.read_json(Path(root) / C.rel(RC.result_path(rnd)))
    out = {}
    for arm in R2.arm_names(root, rnd):
        a = cal["arms"][arm]
        ent = R2.arm_entry(arm, root)
        terr = a["term_errors_mean_full"]
        ex = {pt: [int(x) for x in v] for pt, v in a["persistent"].items()}
        pts = {}
        for pt, e in terr.items():
            vals = {int(k): float(v) for k, v in e.items()}
            early = [v for k, v in vals.items() if k < EARLY_POSITIONS]
            late = [v for k, v in vals.items() if k >= EARLY_POSITIONS]
            top = sorted(vals.items(), key=lambda kv: -kv[1])[:5]
            pts[pt] = {"by_position": {str(k): round(v, 4) for k, v in sorted(vals.items())},
                       "all": _spread(list(vals.values())),
                       f"first_{EARLY_POSITIONS}": _spread(early), f"from_{EARLY_POSITIONS}": _spread(late),
                       "largest": [{"position": k, "error": round(v, 4)} for k, v in top],
                       "persistent": ex.get(pt, []),
                       "persistent_from_position_8": [x for x in ex.get(pt, []) if x >= EARLY_POSITIONS],
                       "trigger_counts": a["counts"].get(pt, {}),
                       "supervised_positions": a["retained_counts"].get(pt)}
        rob = a.get("rho_robust")
        row = {"key": ent["key"], "geometry": {k: ent["geometry"][k] for k in ("num_attention_heads",
                                                                               "intermediate_size",
                                                                               "num_parameter_blocks",
                                                                               "num_hidden_layers")},
               "points": pts, "rho_full": _spread(a["rho_full"]), "rho_robust": _spread(rob) if rob else None,
               "full_over_robust_median": round(_spread(a["rho_full"])["median"] / _spread(rob)["median"], 2)
               if rob else None,
               "lambda": a["lambda"]["value"], "lambda_raw": round(float(a["lambda"]["raw"]), 4),
               "lambda_x_rho_full": a["weighted"]["lambda_x_rho_full"]}
        m = layer_map(arm, root)
        roles = position_roles(m)
        shared = {}
        for r in roles:
            if r["executions_of_block"] > 1:
                shared.setdefault(r["block"], []).append(r)
        if shared:
            blocks = {}
            for b, rs in sorted(shared.items()):
                one = {}
                for pt in ("attention", "ffn"):
                    e = [float(terr[pt][str(r["position"])]) for r in rs]
                    one[pt] = {"positions": [r["position"] for r in rs], "errors": [round(x, 4) for x in e],
                               "second_over_first": round(e[1] / e[0], 3) if e[0] else None,
                               "directly_supervised": [r["position"] not in set(ex.get(pt, [])) for r in rs]}
                blocks[str(b)] = one
            row["shared_blocks"] = blocks
            row["shared_summary"] = {pt: {"second_worse": sum(1 for v in blocks.values()
                                                              if (v[pt]["second_over_first"] or 0) > 1),
                                          "blocks": len(blocks),
                                          "second_over_first": _spread([v[pt]["second_over_first"] for v in
                                                                        blocks.values()])}
                                     for pt in ("attention", "ffn")}
            row["position_7"] = {pt: {"error": round(float(terr[pt]["7"]), 4), "block": m[7],
                                      "role": roles[7]["kind"], "excluded": 7 in set(ex.get(pt, []))}
                                 for pt in ("attention", "ffn")}
        out[arm] = row
    return {"schema": "aadistill.stage1.multi_operator_initialization.init_errors/v1", "round": rnd.n,
            "computed_utc": C.utc(), "source": C.rel(RC.result_path(rnd)), "run_id": cal["run_id"],
            "arms": out, "reading": "descriptive; never a reason to change a structure, the calibration or a "
                                    "candidate's promotion (maintainer 2027-01-01)"}


def position_roles(layer_to_block: list[int]) -> list[dict]:
    """Each logical position's parameter block and execution, from ``layer_to_block`` alone: ``independent`` (the only
    position that runs its block), else ``first`` / ``second`` (/ ``execution_<n>``) in execution order;
    ``after_repeat`` marks an independent position right after a repeated execution."""
    from collections import Counter
    total, seen, out = Counter(layer_to_block), Counter(), []
    for p, b in enumerate(layer_to_block):
        seen[b] += 1
        n = seen[b]
        kind = "independent" if total[b] == 1 else {1: "first", 2: "second"}.get(n, f"execution_{n}")
        out.append({"position": p, "block": b, "execution": n, "executions_of_block": total[b], "kind": kind,
                    "after_repeat": kind == "independent" and p > 0 and out[p - 1]["execution"] > 1})
    return out


#: the share of the logged training rows read as "the end of training" on the training batches
TAIL_FRACTION = 0.1


def tail_mean(steps: list[dict], point: str, position: int) -> dict:
    """The mean of a position's term over the last tenth of the logged training rows (each the training batch of
    that step: the in-loss term for a supervised position, the no-graph diagnostic for an excluded one)."""
    rows = steps[-max(1, round(len(steps) * TAIL_FRACTION)):]
    vals = [((r.get("module_by_point_layer") or {}).get(point) or {}).get(str(position)) for r in rows]
    vals = [float(v) for v in vals if v is not None]
    return {"mean": round(sum(vals) / len(vals), 6) if vals else None, "rows": len(vals),
            "steps": [rows[0]["step"], rows[-1]["step"]] if rows else None}


def _ratio(a, b):
    return None if a is None or not b else round(a / b, 4)


def shared_blocks(evidence: dict[str, Path], root: Path = C.REPO, rnd=None) -> dict:
    """For every arm whose depth map runs a block at more than one position (D24), each shared block's attention and
    FFN module-output error at its first and second execution -- every validation (initialization = step 0, recovery
    = the last) and the training batches' last tenth -- with whether each position's term is in the loss, the
    blocks' means and the second / first ratios, split by whether the second execution is directly supervised. The
    same logical positions of every arm that shares nothing are the reference (a different model at the same depth:
    a position's difficulty, not sharing). Descriptive: the two executions face different teacher layers and
    different inputs, so no ratio is attributed to sharing alone."""
    reg = registered(root, rnd)
    maps = {a: layer_map(a, root) for a in reg["arms"]}
    logs, excl = {}, {}
    for arm in reg["arms"]:
        unit = Path(evidence[arm]) / f"{arm}-s{reg['seed']}" / "train"
        logs[arm] = _rows(unit / "train_log.jsonl")
        mo = (C.read_json(unit / "run_completion.json")["execution"].get("module_output_objective") or {})
        excl[arm] = {pt: {int(x) for x in v} for pt, v in (mo.get("excluded_terms") or {}).items()}
    out = {}
    for arm, m in maps.items():
        roles = position_roles(m)
        pairs = {}
        for r in roles:
            if r["executions_of_block"] > 1:
                pairs.setdefault(r["block"], []).append(r["position"])
        if not pairs:
            continue
        evals = {r["step"]: r for r in logs[arm] if r.get("event") == "eval_result"}
        steps = [r for r in logs[arm] if r.get("event") == "train_step"]
        first_step, last_step = min(evals), max(evals)

        def val(step, point, pos):
            return ((evals[step].get("val_module_by_point_layer") or {}).get(point) or {}).get(str(pos))

        blocks = []
        for b, ps in sorted(pairs.items()):
            p1, p2 = ps[0], ps[1]
            row = {"block": b, "first_position": p1, "second_position": p2}
            for pt in ("attention", "ffn"):
                row[pt] = {
                    "supervised": {"first": p1 not in excl[arm].get(pt, set()),
                                   "second": p2 not in excl[arm].get(pt, set())},
                    "by_validation_step": {str(s): {"first": val(s, pt, p1), "second": val(s, pt, p2)}
                                           for s in sorted(evals)},
                    "training_batches_last_tenth": {"first": tail_mean(steps, pt, p1)["mean"],
                                                    "second": tail_mean(steps, pt, p2)["mean"]},
                    "ratio_second_over_first": {
                        "initialization": _ratio(val(first_step, pt, p2), val(first_step, pt, p1)),
                        "after_recovery": _ratio(val(last_step, pt, p2), val(last_step, pt, p1))}}
            blocks.append(row)

        def at(rows, pt, step):
            f = [x[pt]["by_validation_step"][str(step)]["first"] for x in rows]
            sec = [x[pt]["by_validation_step"][str(step)]["second"] for x in rows]
            rs = [c / a for a, c in zip(f, sec)]
            return {"mean_first": round(sum(f) / len(f), 6), "mean_second": round(sum(sec) / len(sec), 6),
                    "ratio_of_means": _ratio(sum(sec), sum(f)), "mean_of_ratios": round(sum(rs) / len(rs), 4),
                    "second_higher": sum(1 for a, c in zip(f, sec) if c > a), "blocks": len(rows)}

        def summary(rows):
            return {pt: {"initialization": at(rows, pt, first_step), "after_recovery": at(rows, pt, last_step),
                         "by_validation_step": {str(st): at(rows, pt, st) for st in sorted(evals)}}
                    for pt in ("attention", "ffn")}

        sup = [x for x in blocks if x["ffn"]["supervised"]["second"]]
        exc = [x for x in blocks if not x["ffn"]["supervised"]["second"]]
        positions = sorted({p for ps in pairs.values() for p in ps})
        ref = {}
        for other, om in maps.items():
            if other == arm or len(set(om)) != len(om):
                continue
            oe = {r["step"]: r for r in logs[other] if r.get("event") == "eval_result"}
            lo = max(oe)
            ffn = [{"first": ((oe[lo].get("val_module_by_point_layer") or {}).get("ffn") or {}).get(str(x["first_position"])),
                    "second": ((oe[lo].get("val_module_by_point_layer") or {}).get("ffn") or {}).get(str(x["second_position"])),
                    "first_supervised": x["first_position"] not in excl[other].get("ffn", set()),
                    "second_supervised": x["second_position"] not in excl[other].get("ffn", set())}
                   for x in blocks]
            att = [{"first": ((oe[lo].get("val_module_by_point_layer") or {}).get("attention") or {}).get(str(x["first_position"])),
                    "second": ((oe[lo].get("val_module_by_point_layer") or {}).get("attention") or {}).get(str(x["second_position"]))}
                   for x in blocks]
            ref[other] = {"after_recovery_step": lo,
                          "ffn": {"pairs": ffn, "second_higher": sum(1 for x in ffn if x["second"] > x["first"]),
                                  "ratio_of_means": _ratio(sum(x["second"] for x in ffn), sum(x["first"] for x in ffn))},
                          "attention": {"second_higher": sum(1 for x in att if x["second"] > x["first"]),
                                        "ratio_of_means": _ratio(sum(x["second"] for x in att),
                                                                 sum(x["first"] for x in att))}}
        out[arm] = {"layer_to_block": m, "roles": roles, "shared_positions": positions, "blocks": blocks,
                    "validation_steps": sorted(evals), "summary": {"all": summary(blocks),
                                                                  "second_supervised": summary(sup) if sup else None,
                                                                  "second_excluded": summary(exc) if exc else None},
                    "second_supervised_blocks": [x["block"] for x in sup],
                    "second_excluded_blocks": [x["block"] for x in exc],
                    "reference_same_positions_unshared": ref}
    return {"arms": out,
            "source": "layer_to_block: each arm's adopted init record; errors: the train log's eval_result rows "
                      "(val_module_by_point_layer, relative squared error per logical position, 64 packed sequences) "
                      "and its train_step rows (the training batches); supervision: run_completion.json :: "
                      "execution.module_output_objective.excluded_terms",
            "reading": "descriptive: the first and second execution of a block face different teacher layers and "
                       "different inputs, so a higher second-execution error is not attributed to parameter sharing "
                       "alone; the unshared arms at the same logical positions show the positions' own difficulty"}


def settlement(arm: str, root: Path = C.REPO) -> dict | None:
    """The final settlement of ``arm``'s training money beside its closeouts' record (the kind's grant :: ``closed.
    settlement``: per pod the larger of the provider's posted rows and the record); None until the kind is settled."""
    from stages.multi_operator_initialization import rounds as RR
    kind = RR.of_arm(arm).kinds["train"]
    p = Path(root) / C.rel(C.LOGS) / "budget" / "approvals" / f"{kind}_grant.json"
    if not p.is_file():
        return None
    st = ((C.read_json(p).get("kinds") or {}).get(kind) or {}).get("closed", {}).get("settlement")
    if not st or arm not in (st.get("counted_usd") or {}):
        return None
    return {"counted_usd": st["counted_usd"][arm], "counted_usd_by_run": st["counted_usd_by_run"][arm],
            "void_remainder_usd": st["void_remainder_usd"][arm], "settled_utc": st["utc"],
            "snapshot": st["snapshot"], "rule": st["rule"],
            "source": f"{C.rel(p)} :: kinds.{kind}.closed.settlement (the closeouts' all_in_usd is kept beside it)"}


def money(attempts: list[dict], arm: str, root: Path = C.REPO) -> dict:
    """Every attempt's closeout all-in (the record, kept as written) and, once the kind is settled, its settlement."""
    out = {"attempts": attempts, "all_in_usd": round(sum(float(x["all_in_usd"] or 0) for x in attempts), 4)}
    st = settlement(arm, root)
    if st is not None:
        out["settled"] = st
    return out


def settle(doc: dict, root: Path = C.REPO) -> dict:
    """``doc`` (a written analysis) with each arm's settlement beside its closeouts' all-in and the round's total: the
    statistics, readings and ``computed_utc`` untouched (nothing is re-derived but the money's settlement)."""
    total, rec = 0.0, 0.0
    for arm, x in doc["questions"]["arms"].items():
        st = settlement(arm, root)
        if st is None:
            raise AnalysisError(f"{arm}: its kind is not settled")
        x["money"]["settled"] = st
        total += float(st["counted_usd"])
        rec += float(x["money"]["all_in_usd"])
    doc["questions"]["money_settlement"] = {
        "closeouts_all_in_usd": round(rec, 4), "settled_usd": round(total, 4),
        "difference_usd": round(total - rec, 4), "settled_utc": C.utc(),
        "rule": "the closeouts' all_in_usd kept as recorded; settled = per pod the larger of the provider's posted rows "
                "and the record (the grant's settlement, the budget ledger's figure)"}
    return doc


def questions(evidence: dict[str, Path], root: Path = C.REPO, rnd=None) -> dict:
    """The readings the maintainer's round-2 questions 3-5 ask for (descriptive, beside the registered decision):
    each arm's initialization error (its step-0 validation: CE, KD, full and robust MOS, the excluded terms) and
    the same readings after recovery (the last validation); each excluded FFN term at every validation and on the
    training batches (question 4). An excluded term is never in the loss, but its position's parameters still receive
    the gradients of CE, KD, the other MOS terms and every later layer, so its recovery happens WITHOUT that
    position's direct MOS supervision, not through CE + KD alone; it is measured without a graph on every logged
    training step and on the validation set. Also accuracy's cost: every attempt's all-in money from its closeout, the
    formal session's elapsed minutes, the exact training scale (`training`), beside the structure record's compute
    (forward and training FLOPs per token, KV cache, parameters, weight bytes). Each excluded position's role in the
    depth map comes from ``layer_to_block`` (`position_roles`). Three arms and one seed: a table, never a fitted
    relationship."""
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import round2_structure as R2S
    reg = registered(root, rnd)
    struct = {a["arm"]: a for a in C.read_json(Path(root) / C.rel(R2S.structure_path(_r(rnd))))["arms"].values()}
    runs = Path(root) / C.rel(C.LOGS) / "runs"
    out = {}
    for arm in reg["arms"]:
        unit = Path(evidence[arm]) / f"{arm}-s{reg['seed']}"
        log = _rows(unit / "train" / "train_log.jsonl")
        evals = {r["step"]: r for r in log if r.get("event") == "eval_result"}
        steps = [r for r in log if r.get("event") == "train_step"]
        if not evals or not steps:
            raise AnalysisError(f"{arm}: no training log with validations at {unit}")
        first, last = evals[min(evals)], evals[max(evals)]

        def reading(r: dict) -> dict:
            d = r.get("val_module_diagnostic") or {}
            return {"step": r["step"], "val_ce": r["val_ce"], "val_kd": r["val_kd"], "mos_full": d.get("mos_full"),
                    "mos_robust": d.get("mos_robust"),
                    "excluded_ffn_mean": ((d.get("by_point") or {}).get("ffn") or {}).get("excluded")}
        diag = ((first.get("val_module_diagnostic") or {}).get("diagnosed_terms") or {}).get("ffn", [])
        terms = {str(k): {str(s): ((e.get("val_module_by_point_layer") or {}).get("ffn") or {}).get(str(k))
                          for s, e in sorted(evals.items())} for k in diag}
        roles = {r["position"]: r for r in position_roles(layer_map(arm, root))}
        attempts = []
        for d in sorted(runs.glob(f"{_r(rnd).kinds['train']}_*")):
            a = d / "governance" / "authorization.json"
            o = d / "closeout" / "outcome.json"
            if a.is_file() and (C.read_json(a).get("stage_conditions") or {}).get("arm") == arm and o.is_file():
                doc = C.read_json(o)
                attempts.append({"run_id": d.name, "status": doc.get("status"), "terminal": doc.get("terminal"),
                                 "all_in_usd": (doc.get("money") or {}).get("all_in_usd"),
                                 "elapsed_minutes": (doc.get("money") or {}).get("elapsed_minutes")})
        formal = [x for x in attempts if x["status"] == "COMPLETE"]
        tr = training(unit, arm, steps, root)
        s = struct[arm]
        out[arm] = {
            "initialization": reading(first), "after_recovery": reading(last),
            "excluded_ffn_terms": {"positions": diag, "by_validation_step": terms,
                                   "training_batches_last_tenth": {str(k): tail_mean(steps, "ffn", int(k)) for k in diag},
                                   "roles": {str(k): roles[int(k)] for k in diag},
                                   "supervision": "never in the loss; the position's parameters still receive CE, KD, "
                                                  "the other MOS terms' and the later layers' gradients; measured "
                                                  "without a graph on each logged training step and each "
                                                  "validation"},
            "training": {**tr, "formal_session": formal[-1] if formal else None,
                         "training_flops_estimate": {
                             "flops": tr["exposure"]["cumulative"]["executed_positions"]
                             * s["flops_per_token"]["training_flops_per_token"]["with_attention"],
                             "rule": "the exact executed positions x the structure record's training FLOPs per token "
                                     "(the student's forward and backward and the teacher's forward, attention at the "
                                     "mean context): an estimate, not a measurement"}},
            "money": money(attempts, arm, root),
            "compute": {"parameters": s["final"]["num_parameters"], "allocation": s["final"]["allocation"],
                        "geometry": s["geometry"], "forward_flops_per_token": s["flops_per_token"],
                        "kv_cache": s["kv_cache"],
                        "weights_bf16_bytes": s["final"]["checkpoint_bytes"]["init_bf16"]}}
    return {"arms": out, "shared_blocks": shared_blocks(evidence, root, rnd),
            "rule": "descriptive, one seed; initialization = the step-0 validation (64 packed sequences), after "
                    "recovery = the last validation; money = every attempt's closeout all-in; compute = the structure "
                    "record (round2_structure)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "check", "settle", "init-errors"))
    ap.add_argument("--evidence", action="append", default=[], help="<arm>=<secured out dir> (one per arm)")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--round", type=int, default=2)
    a = ap.parse_args(argv)
    from stages.multi_operator_initialization import rounds as RR
    rnd = RR.get(a.round)
    if a.cmd == "check":
        reg = registered(rnd=rnd)
        print(json.dumps({"pairs": reg["pairs"], "seed": reg["seed"]}, indent=1))
        return 0
    if a.cmd == "init-errors":
        doc = init_errors(rnd=rnd)
        if rnd.n > 2:
            #: the previous round's readings of the same keys beside (descriptive: another start and other widths)
            prev = init_errors(rnd=RR.get(rnd.n - 1))
            doc["reference"] = {"round": rnd.n - 1, "source": prev["source"],
                                "arms": {r["key"]: {"arm": a, **{k: r[k] for k in r if k != "key"}}
                                         for a, r in prev["arms"].items()}}
        dest = C.RESULTS / f"moi_round{rnd.n}_init_errors.json"
        if a.write:
            C.write_json(dest, doc)
            print(f"wrote {C.rel(dest)}")
        print(json.dumps({arm: {"lambda": r["lambda"], "persistent": {p: v["persistent"] for p, v in r["points"].items()},
                                "rho_full_median": r["rho_full"]["median"]} for arm, r in doc["arms"].items()},
                         indent=1))
        return 0
    if a.cmd == "settle":
        doc = settle(C.read_json(result_path(rnd)))
        if a.write:
            C.write_json(result_path(rnd), doc)
            print(f"wrote {C.rel(result_path(rnd))}")
        print(json.dumps(doc["questions"]["money_settlement"], indent=1))
        return 0
    ev = dict(x.split("=", 1) for x in a.evidence)
    doc = run({k: Path(v) for k, v in ev.items()}, rnd=rnd)
    doc["questions"] = questions({k: Path(v) for k, v in ev.items()}, rnd=rnd)
    if a.write:
        C.write_json(result_path(rnd), doc)
        print(f"wrote {C.rel(result_path(rnd))}")
    print(json.dumps(doc["decision"], indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
