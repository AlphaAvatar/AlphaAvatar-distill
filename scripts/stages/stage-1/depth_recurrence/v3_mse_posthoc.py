#!/usr/bin/env python3
"""V3-MSE-R: post-hoc descriptive diagnostics on the sealed evidence (maintainer 2026-12-13; $0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/v3_mse_posthoc.py [--store <V3's secured store/out>] [--write]

Nothing is generated or re-run: every number is re-derived from the sealed generation records, their scored rows and
the committed result (`v3_mse_result.py`, which owns the formal numbers). The rows are the formal comparison's own:
each set's scored digest must equal the result's, and each item's correctness the result's transitions.

On the 570-item static fluid core, per mode, R s20260726 against V3-MSE-R:

* **task families**: the twelve generators -- items, correct, transitions, net, and each unit's terminations;
  how concentrated the net gain is;
* **terminations against correctness**: each item's outcome class (correct; natural termination with a wrong
  answer; natural termination with a protocol or format error; degeneration stop; context-limit hit), the R x V3
  transition matrix, the items where both units terminated naturally, and each unit's accuracy among its own
  naturally terminated items (a conditional reading with a selection difference: never in place of the 570-item
  accuracy);
* **thinking against non-thinking**: per unit, the items right in both modes, in one only, in neither; how V3's
  non-thinking gains overlap its thinking answers; why items right without thinking are wrong with it;
* **degeneration**: generation lengths per outcome class, where degeneration stops fire, the engine's repetition kind,
  whether the stop came inside the thinking span or after `</think>`, the think tag's closure, and degeneration by
  task family;
* **hidden states and gradients** (from the committed result): the 36 logical layers, layer 0, block 14's nine
  executions, the monitor's two gradients, and training against validation CE/KD.

Descriptive and post hoc: no test, no threshold, no causal attribution. A mechanism stated here is a HYPOTHESIS
unless an independent control measured it; the V2 route is cancelled (maintainer 2026-12-13), so none will.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_recurrence import v3_mse_result as V  # noqa: E402

SCHEMA = "aadistill.stage1.depth_recurrence.v3_mse_r_posthoc/v1"
OUT = V.VT.LOGS / "results" / "v3_mse_r_posthoc.json"
ARMS = ("R", "V3")
CLASSES = ("correct", "natural_wrong_answer", "natural_protocol_error", "degeneration_stop", "context_limit_hit",
           "other_stop")
#: the two families the maintainer's review named (non-thinking 4/48 -> 21/48 and 15/48 -> 24/48)
NAMED = ("counterfactual_arith@v1", "defined_ops@v1")
TAIL = 512


class PosthocError(RuntimeError):
    pass


def outcome(row: dict) -> str:
    """One scored item's outcome class: correctness first, then how the reply stopped."""
    if row["correct"]:
        return "correct"
    stop = row.get("stop_reason")
    if stop == "degeneration":
        return "degeneration_stop"
    if stop == "context_limit":
        return "context_limit_hit"
    if stop == "eos":
        ok = row.get("protocol_valid") and row.get("boxed_present") and row.get("reason") == "wrong_answer"
        return "natural_wrong_answer" if ok else "natural_protocol_error"
    return "other_stop"


def _tail_distinct(ids: list[int] | None, n: int = 4) -> float | None:
    """Distinct n-grams over all n-grams of the reply's last TAIL tokens: low = repetitive. Unrounded: a median is
    taken over these and rounded once (`_r6`), never rounded twice."""
    if not ids or len(ids) < TAIL:
        return None
    t = ids[-TAIL:]
    grams = [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    return len(set(grams)) / len(grams)


def _r6(x: float | None) -> float | None:
    """The one rounding a reported median gets (six decimals); a report rounds from here, once."""
    return round(x, 6) if x is not None else None


def region(think_state: str | None, closed: bool) -> str:
    """Where in the reply a stop fell: the template pre-closes the think span in non-thinking mode, so the whole
    reply is the answer; otherwise before or after the model's own `</think>`."""
    if think_state == "preclosed":
        return "answer_think_preclosed"
    return "after_think_close" if closed else "inside_thinking_span"


def _turn_facts(turn: dict) -> dict:
    raw = turn.get("raw") or ""
    k = raw.find("</think>")
    return {"generated_tokens": int(turn["generated_tokens"]), "degeneration_kind": turn.get("degeneration_kind"),
            "think_state": turn.get("think_state"), "think_closed": k >= 0,
            "region": region(turn.get("think_state"), k >= 0),
            "think_open_in_reply": "<think>" in raw,
            "think_char_fraction": k / len(raw) if k >= 0 and raw else None,
            "tail_distinct_4gram": _tail_distinct(turn.get("output_token_ids"))}


def read_rows(us: dict, result: dict, primary: list[str]) -> dict:
    """``rows[arm][mode][item]``: the formal comparison's scored rows on the static core, each with its sealed
    turn's facts; refused unless the scored digests and every item's correctness are the result's."""
    from stages.teacher_parent_initialization import analysis as TA
    ev = result["evaluation"]
    rows: dict = {k: {} for k in ARMS}
    with tempfile.TemporaryDirectory() as tmp:
        for k in ARMS:
            u = us[k]
            for m, sub in V.DIRS.items():
                gd = Path(u["store"]) / f"{u['arm']}-s{V.SEED}" / sub / "generations"
                got = TA.rescore(gd, f"{k}_{m}", Path(tmp) / f"{k}_{m}")
                key = f"{u['arm']}_s{V.SEED}/{m}"
                if got["digest"] != ev["scored_digests"][key]:
                    raise PosthocError(f"{key}: the generations read are not the ones the result scored")
                static = {r["task_id"]: dict(r) for r in got["static"] if r["task_id"] in set(primary)}
                if len(static) != len(primary):
                    raise PosthocError(f"{key}: {len(static)} static core rows, not {len(primary)}")
                recs = {r["task_id"]: r for r in V._jsonl(gd / f"{V.FLUID}.jsonl")}
                for i, r in static.items():
                    r.update(_turn_facts(recs[i]["turns"][0]), outcome=outcome(r))
                rows[k][m] = static
    for m in V.MODES:
        for k in ARMS:
            if sum(bool(r["correct"]) for r in rows[k][m].values()) != ev["modes"][m]["correct"][k]:
                raise PosthocError(f"{m} {k}: the rows do not score like the result")
        lost = sorted(i for i in primary if rows["R"][m][i]["correct"] and not rows["V3"][m][i]["correct"])
        won = sorted(i for i in primary if not rows["R"][m][i]["correct"] and rows["V3"][m][i]["correct"])
        items = ev["item_changes"][m]["items"]
        if lost != sorted(items["R_right_V3_wrong"]) or won != sorted(items["R_wrong_V3_right"]):
            raise PosthocError(f"{m}: the item transitions are not the result's")
    return rows


def _pct(a: int, n: int) -> float | None:
    return round(100 * a / n, 2) if n else None


def _transitions(R: dict, X: dict, its: list[str]) -> dict:
    c = collections.Counter((bool(R[i]["correct"]), bool(X[i]["correct"])) for i in its)
    out = {"both_right": c[(True, True)], "both_wrong": c[(False, False)],
           "R_right_V3_wrong": c[(True, False)], "R_wrong_V3_right": c[(False, True)]}
    out["net_V3_minus_R"] = out["R_wrong_V3_right"] - out["R_right_V3_wrong"]
    return out


def _stops(rows: dict, its: list[str]) -> dict:
    s = collections.Counter(rows[i].get("stop_reason") for i in its)
    return {"natural_termination": s.get("eos", 0), "degeneration_stop": s.get("degeneration", 0),
            "context_limit_hit": s.get("context_limit", 0),
            "protocol_valid": sum(bool(rows[i].get("protocol_valid")) for i in its)}


def families(R: dict, X: dict) -> dict:
    """Per task family (generator): items, each unit's correct and accuracy, the transitions and net, each unit's
    terminations and outcome classes; and how concentrated the net gain is."""
    fam = collections.defaultdict(list)
    for i, r in R.items():
        fam[r["generator_id"]].append(i)
    out = {}
    for f, its in sorted(fam.items()):
        a, b = sum(bool(R[i]["correct"]) for i in its), sum(bool(X[i]["correct"]) for i in its)
        out[f] = {"n": len(its), "R_correct": a, "V3_correct": b, "R_accuracy_pct": _pct(a, len(its)),
                  "V3_accuracy_pct": _pct(b, len(its)), **_transitions(R, X, its),
                  "terminations": {"R": _stops(R, its), "V3": _stops(X, its)},
                  "outcomes": {"R": dict(collections.Counter(R[i]["outcome"] for i in its)),
                               "V3": dict(collections.Counter(X[i]["outcome"] for i in its))}}
    total = sum(v["net_V3_minus_R"] for v in out.values())
    ranked = sorted(out, key=lambda f: -out[f]["net_V3_minus_R"])
    top2 = sum(out[f]["net_V3_minus_R"] for f in ranked[:2])
    named = sum(out[f]["net_V3_minus_R"] for f in NAMED if f in out)
    return {"by_family": out,
            "concentration": {"net_total": total, "families": len(out),
                              "families_positive": sum(v["net_V3_minus_R"] > 0 for v in out.values()),
                              "families_zero": sum(v["net_V3_minus_R"] == 0 for v in out.values()),
                              "families_negative": sum(v["net_V3_minus_R"] < 0 for v in out.values()),
                              "ranked_by_net": [[f, out[f]["net_V3_minus_R"]] for f in ranked],
                              "top2": {"families": ranked[:2], "net": top2, "share_of_net": round(top2 / total, 4)
                                       if total else None, "net_without_them": total - top2},
                              "named_by_review": {"families": list(NAMED), "net": named,
                                                  "share_of_net": round(named / total, 4) if total else None,
                                                  "net_without_them": total - named}}}


def terminations(R: dict, X: dict) -> dict:
    """The R x V3 outcome-class matrix, the items both units terminated naturally, and each unit's accuracy among
    its own naturally terminated items (selection differs between the units: descriptive only)."""
    its = sorted(R)
    mat = {a: {b: 0 for b in CLASSES} for a in CLASSES}
    for i in its:
        mat[R[i]["outcome"]][X[i]["outcome"]] += 1
    nat = [i for i in its if R[i].get("stop_reason") == "eos" and X[i].get("stop_reason") == "eos"]

    def natural(rows: dict) -> dict:
        n = [i for i in its if rows[i].get("stop_reason") == "eos"]
        c = sum(bool(rows[i]["correct"]) for i in n)
        return {"naturally_terminated": len(n), "correct": c, "accuracy_pct": _pct(c, len(n)),
                "correct_outside_natural_termination": sum(bool(rows[i]["correct"]) for i in its if i not in set(n))}
    return {"classes": list(CLASSES), "matrix_R_rows_V3_columns": mat,
            "outcome_counts": {"R": dict(collections.Counter(R[i]["outcome"] for i in its)),
                               "V3": dict(collections.Counter(X[i]["outcome"] for i in its))},
            "both_naturally_terminated": {"n": len(nat), **_transitions(R, X, nat),
                                          "R_correct": sum(bool(R[i]["correct"]) for i in nat),
                                          "V3_correct": sum(bool(X[i]["correct"]) for i in nat)},
            "accuracy_among_own_natural_terminations": {"R": natural(R), "V3": natural(X)},
            "caveat": "conditional on how each unit stopped: the two units' naturally terminated sets differ, so "
                      "these rates are descriptive and never replace the 570-item accuracy"}


def modes(rows: dict) -> dict:
    """Per unit, thinking against non-thinking on the same 570 items; V3's non-thinking gains against its thinking
    answers; the thinking outcome of every item right only without thinking."""
    out = {}
    for k in ARMS:
        T, N = rows[k]["H-T"], rows[k]["H-N"]
        its = sorted(T)
        t = {i for i in its if T[i]["correct"]}
        n = {i for i in its if N[i]["correct"]}
        fam = collections.defaultdict(lambda: collections.Counter())
        for i in its:
            g = T[i]["generator_id"]
            fam[g]["only_thinking"] += i in t - n
            fam[g]["only_non_thinking"] += i in n - t
        out[k] = {"both_modes": len(t & n), "only_thinking": len(t - n), "only_non_thinking": len(n - t),
                  "neither": len(set(its) - t - n), "thinking_correct": len(t), "non_thinking_correct": len(n),
                  "either_mode_correct": len(t | n),
                  "jaccard": round(len(t & n) / len(t | n), 4) if t | n else None,
                  "only_non_thinking_by_thinking_outcome": dict(collections.Counter(T[i]["outcome"] for i in n - t)),
                  "only_thinking_by_non_thinking_outcome": dict(collections.Counter(N[i]["outcome"] for i in t - n)),
                  "by_family": {g: dict(c) for g, c in sorted(fam.items())}}
    R, X = rows["R"], rows["V3"]
    its = sorted(R["H-N"])
    out["either_mode_coverage"] = {
        "items": len(its), "R": out["R"]["either_mode_correct"], "V3": out["V3"]["either_mode_correct"],
        "V3_minus_R": out["V3"]["either_mode_correct"] - out["R"]["either_mode_correct"],
        "reading": "post hoc: the union of the items each unit answers correctly in at least one of its two modes; "
                   "not a deployment accuracy (no deployment picks the right mode per item) and not a formal metric"}
    gains = [i for i in its if not R["H-N"][i]["correct"] and X["H-N"][i]["correct"]]
    out["V3_non_thinking_gains"] = {
        "n": len(gains),
        "V3_thinking_also_correct": sum(bool(X["H-T"][i]["correct"]) for i in gains),
        "R_thinking_correct": sum(bool(R["H-T"][i]["correct"]) for i in gains),
        "R_both_modes_wrong": sum(not R["H-T"][i]["correct"] for i in gains),
        "V3_thinking_outcome": dict(collections.Counter(X["H-T"][i]["outcome"] for i in gains)),
        "R_non_thinking_outcome": dict(collections.Counter(R["H-N"][i]["outcome"] for i in gains))}
    return out


def focus(rows: dict, fams: tuple[str, ...] = NAMED) -> dict:
    """The named families: per unit and mode their correct count, outcome classes and median reply length; and, per
    unit, the thinking outcome of the items right only without thinking."""
    out = {}
    for f in fams:
        its = sorted(i for i, r in rows["R"]["H-T"].items() if r["generator_id"] == f)
        if not its:
            continue
        cell = {}
        for k in ARMS:
            for m in V.MODES:
                rs = [rows[k][m][i] for i in its]
                cell[f"{k}/{m}"] = {"correct": sum(bool(r["correct"]) for r in rs),
                                    "outcomes": dict(collections.Counter(r["outcome"] for r in rs)),
                                    "generated_tokens_median": V._q([r["generated_tokens"] for r in rs], 0.5)}
            only_n = [i for i in its if rows[k]["H-N"][i]["correct"] and not rows[k]["H-T"][i]["correct"]]
            cell[f"{k}/only_non_thinking"] = {"n": len(only_n), "thinking_outcome": dict(collections.Counter(
                rows[k]["H-T"][i]["outcome"] for i in only_n))}
        out[f] = {"n": len(its), **cell}
    return out


def _quant(xs: list[float]) -> dict | None:
    if not xs:
        return None
    return {"n": len(xs), "p10": V._q(xs, 0.1), "p50": V._q(xs, 0.5), "p90": V._q(xs, 0.9), "max": max(xs),
            "mean": round(statistics.fmean(xs), 1)}


BUCKETS = ((0, 1024), (1024, 2048), (2048, 4096), (4096, 1 << 30))


def degeneration(rows: dict) -> dict:
    """Per unit and mode on the static core: lengths per outcome class, where degeneration stops fire, the engine's
    repetition kind, whether the stop came before or after `</think>`, the think tag's closure, per family."""
    out = {}
    for k in ARMS:
        for m in V.MODES:
            rs = rows[k][m]
            by_cls = collections.defaultdict(list)
            for r in rs.values():
                by_cls[r["outcome"]].append(r["generated_tokens"])
            deg = [r for r in rs.values() if r.get("stop_reason") == "degeneration"]
            ctx = [r for r in rs.values() if r.get("stop_reason") == "context_limit"]
            nat = [r for r in rs.values() if r.get("stop_reason") == "eos"]
            kinds = collections.Counter(r["degeneration_kind"] for r in deg)
            fam = collections.defaultdict(collections.Counter)
            for r in rs.values():
                fam[r["generator_id"]][r.get("stop_reason")] += 1
            out[f"{k}/{m}"] = {
                "items": len(rs),
                "generated_tokens": {"all": _quant([r["generated_tokens"] for r in rs.values()]),
                                     "by_outcome": {c: _quant(v) for c, v in sorted(by_cls.items())}},
                "degeneration_stop": {
                    "n": len(deg), "kinds": dict(kinds),
                    "trigger_position_tokens": _quant([r["generated_tokens"] for r in deg]),
                    "trigger_position_buckets": {f"{a}-{b if b < 1 << 30 else 'end'}":
                                                 sum(a <= r["generated_tokens"] < b for r in deg) for a, b in BUCKETS},
                    "region": dict(collections.Counter(r["region"] for r in deg)),
                    "tail_distinct_4gram_median_by_kind": {
                        kd: _r6(V._q([r["tail_distinct_4gram"] for r in deg if r["degeneration_kind"] == kd
                                      and r["tail_distinct_4gram"] is not None], 0.5)) for kd in sorted(kinds)}},
                "context_limit_hit": {"n": len(ctx), "region": dict(collections.Counter(r["region"] for r in ctx))},
                "natural_termination": {"n": len(nat), "region": dict(collections.Counter(r["region"] for r in nat)),
                                        "think_char_fraction_median":
                                            _r6(V._q([r["think_char_fraction"] for r in nat
                                                      if r["think_char_fraction"] is not None], 0.5))},
                "think_state": dict(collections.Counter(r["think_state"] for r in rs.values())),
                "think_open_in_reply": sum(r["think_open_in_reply"] for r in rs.values()),
                "by_family": {g: {"degeneration_stop": c.get("degeneration", 0),
                                  "context_limit_hit": c.get("context_limit", 0),
                                  "natural_termination": c.get("eos", 0)} for g, c in sorted(fam.items())}}
    return out


def hidden_and_gradients(result: dict) -> dict:
    """From the committed result: the layers' change, layer 0, block 14's nine executions with what enters and leaves
    it, the monitor's two gradients, and training against validation CE/KD (V3 - R at each validation)."""
    L = result["layers"]
    rows = L["by_layer"]
    end_ratio = [r["probe_norm_ratio"][1] for r in rows]
    tr = result["training"]
    sched = result["structure"]["V3"]["layer_to_block"]
    b14 = [p for p, b in enumerate(sched) if b == 14]
    enter, leave = b14[0] - 1, b14[-1] + 1
    prop = []
    for v in tr["V3"]["validation"]:
        sp = v.get("state_probe") or {}
        if not sp:
            continue
        e = [sp[str(p)]["rel_sq_err"] for p in b14]
        prop.append({"step": v["step"], "entering_layer": [enter, sp[str(enter)]["rel_sq_err"]],
                     "executions": e, "increments": [round(b - a, 6) for a, b in zip(e, e[1:])],
                     "leaving_layer": [leave, sp[str(leave)]["rel_sq_err"]],
                     "growth_over_executions": round(e[-1] - e[0], 6),
                     "last_over_first": round(e[-1] / e[0], 6) if e[0] else None})
    mon = [s for s in result["monitor"]["summary"] if "rho" in s]
    after = [s for s in mon if s["step"] > 0]

    def interval_mean(curve: list[dict], lo: int, hi: int, key: str) -> float | None:
        xs = [c[key] for c in curve if lo < c["step"] <= hi and c.get(key) is not None]
        return round(statistics.fmean(xs), 6) if xs else None
    gap = []
    vals = {k: {v["step"]: v for v in tr[k]["validation"]} for k in ARMS}
    steps = sorted(set(vals["R"]) & set(vals["V3"]))
    logged = {k: {c["step"]: c for c in tr[k]["curve"]} for k in ARMS}
    paired = sorted(set(logged["R"]) & set(logged["V3"]))

    def below(key: str, ss: list[int]) -> int:
        return sum(logged["V3"][s][key] < logged["R"][s][key] for s in ss)
    for lo, hi in zip(steps, steps[1:]):
        ss = [s for s in paired if lo < s <= hi]
        row = {"step": hi, "train_interval": [lo + 1, hi],
               "logged_rows": sum(1 for c in tr["V3"]["curve"] if lo < c["step"] <= hi),
               "rows_V3_below_R": {key: below(key, ss) for key in ("ce", "kd")}}
        for key in ("ce", "kd"):
            t = {k: interval_mean(tr[k]["curve"], lo, hi, key) for k in ARMS}
            vv = {k: vals[k][hi][f"val_{key}"] for k in ARMS}
            row[key] = {"train": t, "val": vv,
                        "train_V3_minus_R": round(t["V3"] - t["R"], 6) if None not in t.values() else None,
                        "val_V3_minus_R": round(vv["V3"] - vv["R"], 6)}
        row["V3_hidden"] = {"train": interval_mean(tr["V3"]["curve"], lo, hi, "hidden"),
                            "val": vals["V3"][hi].get("val_hidden")}
        gap.append(row)
    return {
        "layers": {"probe": L["probe"], "validation": L["validation"],
                   "layer_0": rows[0], "end_norm_ratio_range": [round(min(end_ratio), 4), round(max(end_ratio), 4)],
                   "largest_end_error": sorted(([r["layer"], r["probe_rel_sq_err"][1]] for r in rows),
                                               key=lambda x: -x[1])[:5]},
        "block14": {"logical_layers": b14, "probe": prop},
        "monitor": {"nodes": [{"step": s["step"], "batch": s["batch"], "rho": s["rho"], "cos": s["cos"],
                               "cos_total": s["cos_total"]} for s in mon],
                    "after_step0": {"cos_range": [min(s["cos"] for s in after), max(s["cos"] for s in after)],
                                    "cos_negative": sum(s["cos"] < 0 for s in after), "of": len(after),
                                    "rho_range": [min(s["rho"] for s in after), max(s["rho"] for s in after)],
                                    "cos_total_min": min(s["cos_total"] for s in after)}},
        "train_vs_validation": gap,
        "train_rows_paired": {
            "rows": len(paired), "R_only": len(set(logged["R"]) - set(paired)),
            "V3_only": len(set(logged["V3"]) - set(paired)),
            **{key: {"V3_below_R": below(key, paired),
                     "V3_above_R": sum(logged["V3"][s][key] > logged["R"][s][key] for s in paired),
                     "equal": sum(logged["V3"][s][key] == logged["R"][s][key] for s in paired)} for key in ("ce", "kd")},
            "reading": "row by row (the same step: the same seed, data order and batch): V3's training CE/KD is above "
                       "R's in most logged rows, not in all; 'higher' holds for the interval means between two "
                       "validations, not for every row"},
        "hypotheses": [
            "H1 (untested): the hidden-state term regularizes; V3-MSE-R fits the repeated training data less "
            "(higher training CE/KD than R) and generalizes better on the validation sequences",
            "H2 (untested): one shared block cannot match the nine distinct teacher transformations it replaces, so "
            "the error still grows over block 14's executions after training",
            "H3 (untested): layer 0's small regression is the cost of sharing the objective across 36 layers; its "
            "absolute error stays the lowest of all layers"]}


def run(store: Path | None = None, root: Path = REPO) -> dict:
    from stages.depth_merge import common as DC
    from stages.teacher_parent_initialization import analysis as TA
    result = json.loads((Path(root) / V.rel(V.RESULT)).read_text())
    us = V.units(store, root)
    for k in ARMS:
        if us[k]["final_sha256"] != result["units"][k]["final_sha256"]:
            raise PosthocError(f"{k}: the unit read is not the result's")
    primary = TA.registered_items(DC.design())
    rows = read_rows(us, result, primary)
    return {"schema": SCHEMA, "result": V.rel(V.RESULT), "seed": V.SEED, "items": len(primary),
            "units": {k: {"arm": us[k]["arm"], "final_sha256": us[k]["final_sha256"]} for k in ARMS},
            "families": {m: families(rows["R"][m], rows["V3"][m]) for m in V.MODES},
            "terminations": {m: terminations(rows["R"][m], rows["V3"][m]) for m in V.MODES},
            "modes": modes(rows),
            "named_families": focus(rows),
            "degeneration": degeneration(rows),
            "hidden_and_gradients": hidden_and_gradients(result),
            "scope": "post hoc and descriptive, on the sealed evidence: no generation, no test, no threshold; a "
                     "mechanism is a hypothesis unless an independent control measured it",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run(Path(a.store) if a.store else None)
    if a.write:
        OUT.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    print(json.dumps({m: doc["families"][m]["concentration"] for m in V.MODES}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
