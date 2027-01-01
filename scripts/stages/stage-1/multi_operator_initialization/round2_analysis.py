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


class AnalysisError(RuntimeError):
    pass


def registered(root: Path = C.REPO) -> dict:
    """The pairs (arm names, in registered order), the seed and one arm's design (the three designs share the
    analysis block verbatim: checked)."""
    from stages.multi_operator_initialization import round2 as R2
    names = R2.arm_names(root)
    designs = {a: C.read_json(Path(root) / C.rel(R2.design_path(a))) for a in names}
    blocks = {json.dumps(d["analysis"], sort_keys=True) for d in designs.values()}
    if len(blocks) != 1:
        raise AnalysisError("the three round-2 designs register different analyses")
    d = designs[names[0]]
    pairs = [tuple(p) for p in d["analysis"]["comparisons"]]
    if len(pairs) != 3 or sorted({a for p in pairs for a in p}) != sorted(names):
        raise AnalysisError(f"the registered pairs {pairs} are not three pairs over the three arms")
    seeds = {int(s) for x in designs.values() for a in x["arms"].values() for s in a["seeds"]}
    if len(seeds) != 1:
        raise AnalysisError(f"the arms register seeds {sorted(seeds)}; round 2 reads one")
    return {"pairs": pairs, "seed": seeds.pop(), "design": d, "arms": names}


def decide_from(y: dict, reg: dict, groups: dict) -> dict:
    """The registered decision on per-item correctness ``y[arm][mode][seed][item]``."""
    from stages.single_operator_budget import analysis as SA
    return SA.decide(y, reg["pairs"], groups, [reg["seed"]])


def run(evidence: dict[str, Path], root: Path = C.REPO, tmp: Path | None = None) -> dict:
    from stages.ffn_attention_allocation import analysis as FA
    from stages.multi_operator_initialization import analysis as A
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    reg = registered(root)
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


def questions(evidence: dict[str, Path], root: Path = C.REPO) -> dict:
    """The readings the maintainer's round-2 questions 3-5 ask for (descriptive, beside the registered decision):
    each arm's initialization error (its step-0 validation: CE, KD, full and robust MOS, the excluded terms) and
    the same readings after recovery (the last validation); each excluded FFN term at every validation (question 4:
    recovered through CE + KD alone, the term never in the loss); and accuracy's cost -- every attempt's all-in money
    from its closeout, the formal session's elapsed minutes, step time and tokens seen -- beside the structure
    record's compute (forward and training FLOPs per token, KV cache, parameters, weight bytes). Three arms and one
    seed: a table, never a fitted relationship."""
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import round2_structure as R2S
    reg = registered(root)
    struct = {a["arm"]: a for a in C.read_json(Path(root) / C.rel(R2S.structure_path()))["arms"].values()}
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
        attempts = []
        for d in sorted(runs.glob(f"{L.R2TRAIN}_*")):
            a = d / "governance" / "authorization.json"
            o = d / "closeout" / "outcome.json"
            if a.is_file() and (C.read_json(a).get("stage_conditions") or {}).get("arm") == arm and o.is_file():
                doc = C.read_json(o)
                attempts.append({"run_id": d.name, "status": doc.get("status"), "terminal": doc.get("terminal"),
                                 "all_in_usd": (doc.get("money") or {}).get("all_in_usd"),
                                 "elapsed_minutes": (doc.get("money") or {}).get("elapsed_minutes")})
        formal = [x for x in attempts if x["status"] == "COMPLETE"]
        secs = [r["seconds"] for r in steps if r.get("seconds")]
        s = struct[arm]
        out[arm] = {
            "initialization": reading(first), "after_recovery": reading(last),
            "excluded_ffn_terms": {"positions": diag, "by_validation_step": terms},
            "training": {"steps": max(r["step"] for r in steps), "tokens_seen": steps[-1].get("tokens_seen"),
                         "step_seconds_mean": round(sum(secs) / len(secs), 4) if secs else None,
                         "formal_session": formal[-1] if formal else None},
            "money": {"attempts": attempts, "all_in_usd": round(sum(float(x["all_in_usd"] or 0) for x in attempts), 4)},
            "compute": {"parameters": s["final"]["num_parameters"], "allocation": s["final"]["allocation"],
                        "geometry": s["geometry"], "forward_flops_per_token": s["flops_per_token"],
                        "kv_cache": s["kv_cache"],
                        "weights_bf16_bytes": s["final"]["checkpoint_bytes"]["init_bf16"]}}
    return {"arms": out,
            "rule": "descriptive, one seed; initialization = the step-0 validation (64 packed sequences), after "
                    "recovery = the last validation; money = every attempt's closeout all-in; compute = the structure "
                    "record (round2_structure)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "check"))
    ap.add_argument("--evidence", action="append", default=[], help="<arm>=<secured out dir> (one per arm)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        reg = registered()
        print(json.dumps({"pairs": reg["pairs"], "seed": reg["seed"]}, indent=1))
        return 0
    ev = dict(x.split("=", 1) for x in a.evidence)
    doc = run({k: Path(v) for k, v in ev.items()})
    doc["questions"] = questions({k: Path(v) for k, v in ev.items()})
    if a.write:
        C.write_json(RESULT, doc)
        print(f"wrote {C.rel(RESULT)}")
    print(json.dumps(doc["decision"], indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
