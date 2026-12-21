#!/usr/bin/env python3
"""U-FL's two training seeds (maintainer decisions 2026-12-20 and 2026-12-21; $0, dev box): the original U-FL
(`depth_loop_ufl_mse`) at seed 20260726 (its sealed FL unit) and at seed 20260801 (kind
``v3_mse_ufl_train_s20260801``), both modes, read exactly as the seed-2 design's frozen ``analysis`` block says.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/ufl_seed2_result.py [--write]

Everything is read from the committed evidence and the secured stores by the existing readers, never retyped:

* **the units** (each checked as its registered result, `depth_end_residual_selection.analysis.condition_check`):
  U-FL at seed 20260726 (`fl_b_result.fl_unit`) and at seed 20260801 (this kind's one completed training, under the
  seed-2 design); R at both seeds (`depth_margin_selection.seed2_analysis.registered_units`: R1, R2); V3-MSE-R at
  seed 20260726 (`v3_mse_result.units`);
* **eval-set-1, both modes**: the 570-item static fluid core (558 independence groups):
  - per seed, each unit's correct of 570 and accuracy; both U-FL seeds always reported;
  - the two-seed mean per mode, its interval resampling whole groups with each item's two seeds together (the
    pooled group statistic of `single_operator_budget.analysis._paired` against zero: the mean accuracy), never
    1,140 independent items;
  - the seed difference (seed 20260801 minus seed 20260726), each item paired with itself
    (`single_operator_budget.analysis._paired`), with its per-item transitions; R's seed difference beside it;
  - seed-matched references (AGENTS.md 4.3): U-FL minus R at each seed, and over both seeds
    (`single_operator_budget.analysis.pair_comparison`, ``test=False``); U-FL minus V3-MSE-R at seed 20260726 only;
* **beside**: terminations, every formal unit (`seed2_analysis.formal_rows`), decoding and the KV cache
  (`v3_mse_result.decoding`, `kv_cache`), the training and validation curves, the per-layer readings, the gradient
  monitor (diagnostics, never a substitute for the formal evaluation and never a threshold), money.

Descriptive (the design's ``no_rule``): no test, winner, promotion threshold, third seed or baseline replacement; no
multiplicity correction; the intervals describe item sampling at fixed checkpoints, and two seeds do not
characterize training randomness. R stays the Stage 1 depth baseline; eval-set-1 is development-exposed.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_recurrence import fl_b_result as FB  # noqa: E402
from stages.depth_recurrence import ufl_seed2 as U  # noqa: E402
from stages.depth_recurrence import v3_mse_result as VR  # noqa: E402

SCHEMA = "aadistill.stage1.depth_recurrence.ufl_seed2_result/v1"
S1, S2 = 20260726, U.SEED
MODES, DIRS = VR.MODES, VR.DIRS
RESULT = U.LOGS / "results" / "ufl_seed2_result.json"
GRANT = U.LOGS / "budget/approvals/dmr1_v3_mse_ufl_train_s20260801_grant.json"
#: U1 / U2: U-FL at the two seeds; R1 / R2: R at the same seeds; V3: V3-MSE-R at seed 20260726
SEED_OF = {"U1": S1, "U2": S2, "R1": S1, "R2": S2, "V3": S1}


class ResultError(RuntimeError):
    pass


def pct(x: float) -> float:
    return round(100 * x, 2)


def row(r: dict) -> dict:
    return {"estimate_pp": pct(r["delta"]), "ci95_pp": [pct(v) for v in r["effect_interval"]["ci95_percentile"]],
            "n_paired_records": r["n_paired_records"]}


def seed2_unit(root: Path = REPO) -> dict:
    """The seed-2 unit's one completed training of this kind: the committed runs whose evidence holds its verified
    final (exactly one distinct final), read from the latest such run holding both modes' evaluations."""
    finals: dict[str, list[Path]] = {}
    for fp in sorted((Path(root) / U.rel(U.LOGS) / "runs").glob(f"{U.KIND}_*/evidence/**/{U.UNIT}/final.json")):
        doc = json.loads(fp.read_text())
        sha = (doc.get("files_sha256") or {}).get("model.safetensors")
        if sha and doc.get("verified"):
            finals.setdefault(sha, []).append(fp.parent)
    if len(finals) != 1:
        raise ResultError(f"{U.UNIT}: needs exactly one completed final among the kind's committed runs, found "
                          f"{len(finals)}")
    sha, dirs = next(iter(finals.items()))
    full = [d for d in dirs if all((d / FB.DIRS[m]).is_dir() for m in MODES)]
    if not full:
        raise ResultError(f"{U.UNIT}: no committed run holds both modes' evaluations of final {sha[:12]}")
    ev = full[-1]
    runs = Path(root) / U.rel(U.LOGS) / "runs"
    run = ev.relative_to(runs).parts[0]
    inner = ev.relative_to(runs / run / "evidence")
    store = VR._expand(f"~/aad-artifacts/stage1_depth_recurrence/{run}/store/out") / inner.parent
    return {"arm": U.ARM, "final_sha256": sha, "evidence_dir": ev, "store": store, "training_run": run,
            "runs_holding_the_final": sorted({d.relative_to(runs).parts[0] for d in dirs})}


def units(root: Path = REPO) -> dict:
    from stages.depth_margin_selection import seed2_analysis as RS
    r = RS.registered_units(root)
    return {"U1": {**FB.fl_unit(U.ARM, root), "seed": S1, "design": None, "bind": True},
            "U2": {**seed2_unit(root), "seed": S2, "design": U.rel(U.DESIGN), "bind": True},
            "R1": {**r["R1"], "bind": False}, "R2": {**r["R2"], "bind": False},
            "V3": {**VR.units(None, root)["V3"], "seed": S1, "design": None, "bind": False}}


def evaluation(us: dict) -> dict:
    """Per mode, as the design's ``analysis`` block registers it (module docstring)."""
    from stages.depth_end_residual_selection import analysis as EA
    from stages.depth_margin_selection import mix_training as MT
    from stages.depth_margin_selection import seed2_analysis as RS
    from stages.depth_merge import analysis as DA
    from stages.depth_merge import common as DC
    from stages.single_operator_budget import analysis as SA
    from stages.single_operator_budget import common as SC
    from stages.teacher_parent_initialization import analysis as TA
    checks = {k: EA.condition_check(k, u["store"], u["arm"], u["seed"], u["final_sha256"], u["evidence_dir"],
                                    design=u.get("design")) for k, u in us.items()}
    bad = [b for v in checks.values() for b in v["problems"]]
    if bad:
        raise ResultError(f"a unit read is not its registered result: {bad[:6]}")
    primary = TA.registered_items(DC.design())
    groups = TA.independence_groups(primary, DC.design())
    dirs = DC.read_json(DC.DESIGN)["evaluation"]["protocol"]["modes"]
    y, terms, rows, digests = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for k, u in us.items():
            before = DC.bind_for(u["arm"], u.get("design")) if u.get("bind") else None
            try:
                yk, dk, tk = DA.read_arm(u["store"], u["arm"], [u["seed"]], primary, Path(tmp) / f"y_{k}")
            finally:
                if before is not None:
                    SC.restore(before)
            digests.update(dk)
            terms[k] = {m: tk[f"{u['arm']}_s{u['seed']}/{m}"] for m in MODES}
            y[k] = {m: yk[m][u["seed"]] for m in MODES}
            for m in MODES:
                if not all(i in y[k][m] for i in primary):
                    raise ResultError(f"{k} {m}: does not cover the {len(primary)} static core items")
                gd = Path(u["store"]) / f"{u['arm']}-s{u['seed']}" / dirs[m]["dir"] / "generations"
                sc = TA.rescore(gd, f"{k}_{m}", Path(tmp) / f"r_{k}_{m}")
                rows[(k, m)] = {x["task_id"]: x for x in sc["static"] if x["task_id"] in set(primary)}
                for i in primary:
                    if int(bool(rows[(k, m)][i]["correct"])) != int(y[k][m][i]):
                        raise ResultError(f"{k} {m} {i}: the item rows do not score like the comparison")
    after = [x for k in us for x in EA.generations_problems(k, checks[k])]
    if after:
        raise ResultError(f"the files scored are not the files checked: {after[:6]}")
    zero = {i: 0 for i in primary}
    modes = {}
    for m in MODES:
        ym = {k: y[k][m] for k in us}
        got: dict = {"correct": {k: sum(int(ym[k][i]) for i in primary) for k in us},
                     "accuracy_pct": {k: pct(sum(int(ym[k][i]) for i in primary) / len(primary)) for k in us}}
        mean = {}
        for arm, (a, b) in (("U-FL", ("U1", "U2")), ("R", ("R1", "R2"))):
            r = SA._paired({S1: ym[a], S2: ym[b]}, {S1: zero, S2: zero}, groups, [S1, S2])
            mean[arm] = {"mean_accuracy_pct": pct(r["delta"]),
                         "ci95_pct": [pct(v) for v in r["effect_interval"]["ci95_percentile"]],
                         "n_records": r["n_paired_records"], "seeds": [S1, S2]}
        got["two_seed_mean"] = {**mean, "pairing": "each independence group's correct count summed over its items and "
                                                   "BOTH seeds; the bootstrap resamples whole groups, so an item's two "
                                                   "seeds move together (never 1,140 independent items)"}
        got["seed_difference"] = {
            "U-FL s20260801 - s20260726": row(SA._paired({0: ym["U2"]}, {0: ym["U1"]}, groups, [0])),
            "R s20260801 - s20260726": row(SA._paired({0: ym["R2"]}, {0: ym["R1"]}, groups, [0])),
            "meaning": "item sampling at the two FIXED checkpoints: one draw of the training seed, not training "
                       "randomness"}
        ref = {"U-FL - R seed 20260726": row(SA._paired({S1: ym["U1"]}, {S1: ym["R1"]}, groups, [S1])),
               "U-FL - R seed 20260801": row(SA._paired({S2: ym["U2"]}, {S2: ym["R2"]}, groups, [S2]))}
        yy = {"U-FL": {m: {S1: ym["U1"], S2: ym["U2"]}}, "R": {m: {S1: ym["R1"], S2: ym["R2"]}}}
        pc = SA.pair_comparison(yy, ("U-FL", "R"), m, groups, [S1, S2], test=False)
        ref["U-FL - R two seeds"] = {**row(pc), "accuracy_pct": {k: pct(v) for k, v in pc["accuracy"].items()},
                                     "pairing": "each item's two seeds kept together and resampled together"}
        per = [ref["U-FL - R seed 20260726"]["estimate_pp"], ref["U-FL - R seed 20260801"]["estimate_pp"]]
        ref["U-FL - R two seeds"]["seeds_agree_in_sign"] = len({(x > 0) - (x < 0) for x in per}) == 1
        ref["U-FL - V3-MSE-R seed 20260726"] = row(SA._paired({S1: ym["U1"]}, {S1: ym["V3"]}, groups, [S1]))
        got["references"] = ref
        modes[m] = got
    changes = {}
    for m in MODES:
        changes[m] = {}
        for a, b in (("U2", "U1"), ("R2", "R1"), ("U1", "R1"), ("U2", "R2")):
            ch = MT.item_changes({"R": rows[(b, m)], "M": rows[(a, m)]})
            changes[m][f"{a}_vs_{b}"] = json.loads(json.dumps(ch).replace("mix", a))
    return {"n_items": len(primary), "n_groups": len(groups), "modes": modes, "terminations": terms,
            "item_changes": changes, "scored_digests": digests,
            "formal": {k: RS.formal_rows(u["evidence_dir"]) for k, u in us.items()}}


def money(root: Path = REPO) -> dict:
    runs = []
    for run in sorted((Path(root) / U.rel(U.LOGS) / "runs").glob(f"{U.KIND}_*")):
        o = run / "closeout/outcome.json"
        doc = json.loads(o.read_text()) if o.is_file() else {}
        runs.append({"run": run.name, "terminal": doc.get("terminal"), "money": doc.get("money"),
                     "minutes": (doc.get("money") or {}).get("elapsed_minutes")})
    g = json.loads((Path(root) / U.rel(GRANT)).read_text())
    return {"attempts": runs,
            "all_in_usd_total": round(sum(float((r["money"] or {}).get("all_in_usd") or 0) for r in runs), 4),
            "ceiling_usd": g.get("ceiling_usd"), "per_session_hard_cap_usd": g.get("per_session_hard_cap_usd"),
            "expected_usd": 27.86, "teardown_reserve_usd": g.get("teardown_reserve_usd")}


def run(root: Path = REPO) -> dict:
    us = units(root)
    scopes = VR.fluid_scopes()
    tr = {k: VR.training(us[k]["evidence_dir"]) for k in ("U1", "U2")}
    d = U.read_json(U.DESIGN)
    return {"schema": SCHEMA, "kind": U.KIND, "arm": U.ARM, "seeds": [S1, S2],
            "units": {k: {"arm": u["arm"], "seed": u["seed"], "unit": f"{u['arm']}-s{u['seed']}",
                          "final_sha256": u["final_sha256"], "training_run": u["training_run"],
                          "evidence_dir": U.rel(Path(u["evidence_dir"])), "store": str(u["store"])}
                      for k, u in us.items()},
            "evaluation": evaluation(us),
            "decoding": {k: VR.decoding(us[k]["store"], us[k]["arm"], scopes, seed=us[k]["seed"])
                         for k in ("U1", "U2", "R1", "R2")},
            "kv_cache": {k: VR.kv_cache(us[k]["store"], us[k]["arm"], seed=us[k]["seed"]) for k in ("U1", "U2")},
            "training": tr,
            "layers": {k: VR.layers(tr[k]) for k in tr},
            "monitor": {k: FB.monitor(us[k]["evidence_dir"]) for k in ("U1", "U2")},
            "money": money(root),
            "analysis": d["analysis"],
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run()
    if a.write:
        RESULT.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    ev = doc["evaluation"]["modes"]
    print(json.dumps({m: {k: ev[m][k] for k in ("correct", "accuracy_pct", "two_seed_mean", "seed_difference",
                                                 "references")} for m in MODES}, indent=1))
    return 0


if __name__ == "__main__":
    #: run as the package's module, so every identity a reader computes names the module as the pod's driver does
    from stages.depth_recurrence import ufl_seed2_result as _package
    raise SystemExit(_package.main())
