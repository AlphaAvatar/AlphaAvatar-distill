#!/usr/bin/env python3
"""V3-MSE (DMR1 variant 3, revised by the maintainer 2026-12-11): the design, the session's bound conditions, the
completion check and the analysis of the pre-training gradient diagnostic of V3-MSE-R ($0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/v3_mse.py \\
        {design [--write] | config [--write] | check | analyze --store <scr>/store/out [--write]}

V3-MSE-R executes R's untrained init (the Stage 1 depth baseline, `stage1.depth.real_margin_v1`, resolved through
`depth_margin_selection.baseline`) on 36 logical layers: block j once per teacher layer of its span, the span read
from R's kept layers in its init record (`layer_merge.spans_from_kept_blocks`), the V2-D rule. Its recovery would add
one hidden-state term to R's ``0.25 CE + KD`` on every logical layer, against the teacher's layer at the same place,
at the KD rows (`aadistill.training.hidden_state`: ``squared_error_v1``, ``layer_relative_squared_error_v1`` or
``relative_squared_error_v1``). Neither the error nor its weight is frozen: this round measures, at the untrained
init and on real training batches, what each candidate does to the gradient (`v3_mse_driver`). Nothing is trained.

* ``design`` -- the design (``v3_mse_design.json``) derived from its records: the baseline, the schedule, the
  configs, the init's execution identity, the batches, the candidates; ``--write`` writes it, else it is checked.
* ``config`` -- the recurrent config of R's blocks (``recurrent_config_real.json``) from R's own config file.
* ``check`` -- the design and the config re-derive.
* ``analyze`` -- the secured records (and ``rows.npz``) -> ``results/v3_mse_diagnostic.json``.

Nothing in ``src/aadistill`` names a layer, a count or this experiment: the schedule, the pairs and the error are
this file's configuration (P3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

KIND = "v3_mse_diag"
DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/v3_mse_design.json"
BASE_CONFIG = REPO / "configs/stages/stage-1/depth_recurrence/base_config_real.json"
RECURRENT_CONFIG = REPO / "configs/stages/stage-1/depth_recurrence/recurrent_config_real.json"
RESULT = REPO / "logs/stages/stage-1/depth_recurrence/results/v3_mse_diagnostic.json"
R_PLAN = REPO / "logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_real.json"
BASELINE_RECORD = REPO / "configs/stages/stage-1/depth_initialization_baseline.json"
SCHEMA = "aadistill.stage1.depth_recurrence.v3_mse_design/v1"
RECORD_SCHEMA = "aadistill.stage1.depth_recurrence.v3_mse_diag.step/v1"
#: the candidates, in the order the gradient passes run them
ERRORS = ("squared_error_v1", "layer_relative_squared_error_v1", "relative_squared_error_v1")
SHORT = {"squared_error_v1": "raw", "layer_relative_squared_error_v1": "layer", "relative_squared_error_v1": "token"}
LAMBDAS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
TARGET_RATIOS = (0.1, 0.25, 0.5, 1.0)
N_BATCHES = 8
#: the maintainer's expected mapping (brief 2026-12-11, teacher layers 1-based): a check, never the source
EXPECTED = [(1, 2), (3, 1), (4, 2), (6, 1), (7, 1), (8, 2), (10, 1), (11, 1), (12, 3), (15, 1), (16, 2), (18, 2),
            (20, 3), (23, 2), (25, 9), (34, 3)]
CATEGORIES = (("attention", (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")),
              ("attention_norm", (".q_norm.", ".k_norm.")),
              ("ffn", (".gate_proj.", ".up_proj.", ".down_proj.")),
              ("block_norm", ("input_layernorm", "post_attention_layernorm")),
              ("final_norm", ("model.norm.",)))


class V3Error(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def read_json(p: Path):
    return json.loads(Path(p).read_text())


# ---- the schedule and the config ----------------------------------------------------------------------------------

def _shipped_only(o, root: Path):
    """The baseline record without its bindings to untracked ``artifacts/`` files absent here: a session ships the
    commit's tracked files only, and this study reads none of those inputs (the calibration items are the selection
    method's, not V3-MSE's). On the dev box every binding is present and checked (attempt 1,
    v3_mse_diag_20261211_100514, refused at setup on exactly this: the pod recomputes the conditions)."""
    if isinstance(o, dict):
        if {"path", "sha256"} <= set(o) and str(o["path"]).startswith("artifacts/") and not (root / o["path"]).is_file():
            return None
        out = {}
        for k, v in o.items():
            w = _shipped_only(v, root)
            if w is not None or v is None:
                out[k] = w
        return out
    if isinstance(o, list):
        return [w for w in (_shipped_only(v, root) for v in o) if w is not None]
    return o


def baseline(root: Path = REPO) -> dict:
    """R's untrained init (`depth_margin_selection.baseline`), every binding the session holds re-checked."""
    from stages.depth_margin_selection import baseline as B
    root = Path(root)
    doc = B.load(root)
    bad = B.problems(_shipped_only(doc, root), root)
    if bad:
        raise V3Error(f"{B.RECORD} does not hold: {bad[:4]}")
    ini = doc["initialization"]
    rec = read_json(root / ini["init_record"]["path"])
    return {"baseline_id": doc["baseline_id"], "teacher": ini["teacher"], "n_layers": ini["n_layers"],
            "keep": ini["keep"], "kept_layers": list(rec["checkpoint"]["kept"]),
            "model_safetensors_sha256": ini["model_safetensors_sha256"], "artifact_digest": ini["artifact_digest"],
            "init_record": ini["init_record"], "placement": ini["placement"],
            "record": {"path": rel(BASELINE_RECORD), "sha256": sha256_file(root / rel(BASELINE_RECORD))}}


def schedule(root: Path = REPO) -> dict:
    """R's kept layers (its init record, through the baseline resolver) -> V2-D's rule: block j executes once per
    teacher layer of its span, consecutively; checked against the maintainer's expected table."""
    from aadistill.initialization.adapters.recurrent_depth import block_calls, schedule_from_spans
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    b = baseline(root)
    spans = spans_from_kept_blocks(int(b["n_layers"]), b["kept_layers"])
    got = schedule_from_spans(spans)
    calls = block_calls(got["layer_to_block"])
    table = [(s[0] + 1, len(s)) for s in spans]
    if table != EXPECTED:
        raise V3Error(f"R's schedule {table} is not the maintainer's expected mapping {EXPECTED}")
    longest = max(range(len(spans)), key=lambda j: (len(spans[j]), -j))
    return {"kept_layers": list(b["kept_layers"]), "spans": [list(s) for s in spans], **got,
            "n_logical_layers": len(got["layer_to_block"]), "n_parameter_blocks": len(spans),
            "calls": {str(j): len(calls[j]) for j in range(len(spans))},
            "table_1based": [{"teacher_layer": t, "calls": n, "supervised_teacher_layers": [s[0] + 1, s[-1] + 1]}
                             for (t, n), s in zip(table, spans)],
            "longest_block": {"block": longest, "teacher_layer_1based": spans[longest][0] + 1,
                              "calls": len(spans[longest]), "logical_layers": list(calls[longest])}}


def config_text(root: Path = REPO) -> str:
    """The recurrent config of R's blocks: R's own config file (re-hashed against its init record) through
    `recurrent_config_from`, two-space JSON + newline."""
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from
    rec = read_json(root / baseline(root)["init_record"]["path"])
    want = rec["checkpoint"]["files_sha256"]["config.json"]
    if sha256_file(BASE_CONFIG) != want:
        raise V3Error(f"{rel(BASE_CONFIG)} is not R's init config ({want[:12]})")
    cfg = recurrent_config_from(read_json(BASE_CONFIG), schedule(root)["layer_to_block"])
    return json.dumps(cfg, indent=2, sort_keys=True) + "\n"


def execution_digest(weights_sha256: str, config_sha256: str) -> str:
    from stages.depth_recurrence.schedule import execution_digest as ED
    return ED(weights_sha256, config_sha256)


def pairs(n_logical: int) -> list[list[int]]:
    """Every logical layer p against teacher layer p (logical layer p stands where teacher layer p stood)."""
    return [[p, p] for p in range(n_logical)]


def unit_config(error: str | None, *, student_path: str, out_dir: str, root: Path = REPO) -> dict:
    """R's seed-20260726 unit config with only the student path, the output, the run name and, for a candidate,
    ``loss.hidden_state`` (weight 1, every logical layer, the KD rows) changed; ``error=None`` is CE + KD alone."""
    import copy
    plan = read_json(root / rel(R_PLAN))
    cfg = copy.deepcopy(plan["units"][0]["config"])
    cfg.update(student_path=student_path, out_dir=out_dir,
               run_name=f"v3_mse_diag_{SHORT.get(error, 'base')}")
    cfg.pop("lineage", None)                         #: checked by the driver against the same records, not the loader
    if error is not None:
        cfg["loss"] = {**cfg["loss"], "hidden_state": {"weight": 1.0, "pairs": pairs(schedule(root)["n_logical_layers"]),
                                                       "rows": "kd", "error": error}}
    return cfg


def steps(total_steps: int, n: int = N_BATCHES) -> list[int]:
    """The batches, fixed before any reading: optimizer steps floor(k x total / n), k = 0 .. n-1, of seed 20260726's
    training stream (`stream_block_indices`), spread over the whole run's three epochs."""
    return [int(k * total_steps // n) for k in range(n)]


# ---- the design -----------------------------------------------------------------------------------------------------

def design_doc(root: Path = REPO) -> dict:
    from aadistill.training import hidden_state as HS
    b, sch = baseline(root), schedule(root)
    plan = read_json(root / rel(R_PLAN))
    unit = plan["units"][0]
    rc = config_text(root)
    rc_sha = hashlib.sha256(rc.encode()).hexdigest()
    w = b["model_safetensors_sha256"]
    return {
        "schema": SCHEMA, "study": "DMR1 variant 3, revised: V3-MSE", "stage": "stage-1",
        "training_execution_stage": "stage3_recovery",
        "status": ("DIAGNOSTIC ONLY (maintainer 2026-12-11): the gradient diagnostic of V3-MSE-R at its untrained init "
                   "on real training batches; the error and its weight are NOT frozen; no training, evaluation, "
                   "V3-MSE-Mix, V2-R or second seed"),
        "question": ("at V3-MSE-R's untrained init, how large is each candidate hidden-state term's gradient against "
                     "0.25 CE + KD's, how aligned, where in the model, and how concentrated in layers and positions"),
        "arms": {
            "R": {"init": "R (stage1.depth.real_margin_v1)", "parameter_blocks": 16, "logical_layers": 16,
                  "auxiliary_loss": None, "use": "reused: R's seed-20260726 unit and evidence"},
            "v1.1-mix": {"init": "R + Alpha (v1.1-mix)", "parameter_blocks": 16, "logical_layers": 16,
                         "auxiliary_loss": None, "use": "reused: CLOSED OUT 2026-12-10, weights retired"},
            "V3-MSE-R": {"init": "R's untrained init, byte for byte, on the recurrent config below",
                         "parameter_blocks": sch["n_parameter_blocks"], "logical_layers": sch["n_logical_layers"],
                         "auxiliary_loss": "hidden-state MSE (error and weight not frozen)", "priority": 1,
                         "this_round": "the pre-training gradient diagnostic only"},
            "V3-MSE-Mix": {"init": "v1.1-mix's untrained init (retired 2026-12-10)",
                           "parameter_blocks": 16, "logical_layers": 36, "auxiliary_loss": "hidden-state MSE",
                           "status": "INTENT REGISTERED ONLY: no init built, no grant, no run",
                           "if_ever_run": ("rebuild the init byte for byte from its selection and build records "
                                           "(dms_mix_select_20261208_204404) and check it against model.safetensors "
                                           "sha256 71a5930d...; never re-select the merge")}},
        "comparison_scope": ("without V2-R (R's blocks recurrent, no auxiliary loss) a future V3-MSE-R vs R comparison "
                             "measures the combined scheme -- recurrence and hidden-state supervision together -- and "
                             "cannot identify the auxiliary loss's causal share"),
        "baseline": {"baseline_id": b["baseline_id"], "record": b["record"], "init_record": b["init_record"],
                     "model_safetensors_sha256": w, "artifact_digest": b["artifact_digest"],
                     "placement": b["placement"]},
        "schedule": {"rule": ("V2-D's: block j (R's kept layer j) executes once per teacher layer of its span S_j -- "
                              "the kept layer and the removed layers after it -- consecutively; logical layer p "
                              "stands where teacher layer p stood; one KV cache entry per logical layer"),
                     **sch},
        "configs": {"base": {"path": rel(BASE_CONFIG), "sha256": sha256_file(BASE_CONFIG),
                             "is": "R's init config.json, byte for byte (relay copy re-hashed)"},
                    "recurrent": {"path": rel(RECURRENT_CONFIG), "sha256": rc_sha}},
        "initialization": {"model_safetensors_sha256": w, "config_json_sha256": rc_sha,
                           "execution_digest": execution_digest(w, rc_sha),
                           "rule": "R's untrained weights, unchanged; no selection, merge, final or new parameter"},
        "objective": {
            "base": "0.25 CE + 1.0 KD (Top-200 + tail, the assistant rows): R's recipe, unchanged",
            "total": "L_base + lambda x L_MSE (lambda and the error NOT frozen)",
            "pairs": "every logical layer p with teacher layer p (36 pairs): every call of a looped block, the first "
                     "included, and every single-call block",
            "read_point": ("the residual stream after the whole block, student and teacher alike; the last logical "
                           "layer against teacher layer 36's output before the final norm"),
            "rows": "the KD rows (assistant prediction positions), the same rows, packing and truncation as KD",
            "teacher": "frozen, no gradient; its states are targets only, never the student's input",
            "student": "full backpropagation through every call (no detach); one parameter object per block",
            "candidates": {SHORT[e]: {"error": e, "objective_id": HS.OBJECTIVE_IDS[e], "reduction": HS.REDUCTION_IDS[e]}
                           for e in ERRORS},
            "numerics": ("float32 accumulation (float64 energy sums); a non-finite target, a zero row energy (token) or "
                         "a zero layer energy (layer) refused; no epsilon, no clamping, no skipped row"),
            "not_in_this_study": "unit-vector normalization, cosine, residual-update or any other auxiliary loss"},
        "diagnostic": {
            "data": {"pack": unit["config"]["data_dir"], "files_sha256": unit["data"]["files_sha256"],
                     "packed_content_sha256": unit["data"]["packed_content_sha256"],
                     "seed": unit["seed"], "batch_size": unit["config"]["batch"]["blocks_per_step"],
                     "micro_batch_size": unit["config"]["batch"]["micro_blocks"],
                     "sequence_length": unit["config"]["block_len"]},
            "batches": {"rule": ("optimizer steps floor(k x 9701 / 8), k = 0..7, of seed 20260726's training stream "
                                 "(stream_block_indices): fixed before any reading; the same batches for every pass"),
                        "steps": steps(int(unit["config"]["schedule"]["total_steps"]))},
            "passes_per_batch": [
                "statistics: no graph; per logical layer and KD row ||s||^2, ||h||^2, ||s-h||^2, <s,h> (float64)",
                "gradient base: (0.25, 1, 0) through train.objective_gradient on a trainer without loss.hidden_state",
                "gradient raw / layer / token: (0, 0, 1) through train.objective_gradient, the error's own trainer",
                ("longest block: the gradient on its parameters of each logical layer's own term from its first call "
                 "on (plain sums for raw and layer, relative for token), summed over the batch")],
            "gradient": ("pre-clip, pre-optimizer .grad of every trainable parameter (each shared parameter once, all "
                         "its calls included); per tensor the float64 squared norms and inner products of base, raw, "
                         "layer and token (raw x token not formed: two GPU slots)"),
            "lambda_grid": list(LAMBDAS), "target_ratios": list(TARGET_RATIOS),
            "formal_estimate": ("one combined pass per candidate (0.25, 1, 1) and one base pass with AdamW-sized state "
                                "buffers allocated beside them (no optimizer step): time and peak memory"),
            "no_training": ("no optimizer.step (each trainer's step is replaced by a refusal), no save, no "
                            "checkpoint; the parameters' digest and the init file's sha256 are equal before and after")},
        "references": "docs/stages/stage-1/depth_recurrence/README.md section 6 (verified against the papers)",
        "budget": {"kind": KIND, "per_session_usd": 3.00, "cumulative_usd": 5.00, "closeout_reserve_usd": 1.00,
                   "project_cap_usd": 1350, "grant": "logs/stages/stage-1/depth_recurrence/budget/approvals/"
                                                       "dmr1_v3_mse_diag_grant.json"},
        "not_authorized": ["V3-MSE-R recovery training", "eval-set-1 evaluation", "V3-MSE-Mix init rebuild or training",
                           "V2-R", "a second seed", "any other auxiliary loss", "raising the project cap or buying storage",
                           "closing Stage 1 depth initialization research"],
        "authorizes": "nothing",
    }


def write_design(root: Path = REPO) -> dict:
    d = design_doc(root)
    RECURRENT_CONFIG.write_text(config_text(root))
    DESIGN.write_text(json.dumps(d, indent=1) + "\n")
    return d


def design(root: Path = REPO) -> dict:
    return read_json(root / rel(DESIGN))


def design_problems(root: Path = REPO) -> list[str]:
    bad = []
    if not (root / rel(RECURRENT_CONFIG)).is_file() or (root / rel(RECURRENT_CONFIG)).read_text() != config_text(root):
        bad.append(f"{rel(RECURRENT_CONFIG)} is not the derivation")
    if not (root / rel(DESIGN)).is_file():
        return bad + [f"{rel(DESIGN)} is not written"]
    want = design_doc(root)
    got = design(root)
    for k in want:
        if got.get(k) != want[k]:
            bad.append(f"design key {k!r} is not the derivation")
    return bad


def conditions(root: Path) -> dict:
    """What the session's artifact binds by value; the pod re-derives it from its own files."""
    from shared import study_engineering as SE
    probs = design_problems(Path(root))
    if probs:
        raise SE.AuthorizationError("; ".join(probs))
    d = design(Path(root))
    return {"v3_mse_design_sha256": sha256_file(Path(root) / rel(DESIGN)),
            "recurrent_config_sha256": d["configs"]["recurrent"]["sha256"],
            "baseline_record_sha256": d["baseline"]["record"]["sha256"],
            "r_init_record_sha256": d["baseline"]["init_record"]["sha256"],
            "r_training_plan_sha256": sha256_file(Path(root) / rel(R_PLAN)),
            "execution_digest": d["initialization"]["execution_digest"]}


# ---- the records and the completion ---------------------------------------------------------------------------------

def records_dir(out: Path) -> Path:
    return Path(out) / "v3_mse_diag" / "steps"


def step_problems(rec: dict | None, step: int, d: dict) -> list[str]:
    """One batch's secured record -> why it is not a valid measurement (empty: valid)."""
    if not isinstance(rec, dict):
        return ["no record"]
    bad = []
    if rec.get("schema") != RECORD_SCHEMA or rec.get("step") != step:
        bad.append("not this batch's record")
    if rec.get("design_sha256") != sha256_file(DESIGN):
        bad.append("measured under another design")
    if rec.get("execution_digest") != d["initialization"]["execution_digest"]:
        bad.append("measured on another initialization")
    passes = rec.get("passes") or {}
    for k in ("base",) + tuple(SHORT[e] for e in ERRORS):
        p = passes.get(k)
        if not p or not all(math.isfinite(float(x)) for x in (p.get("grad_sq_norm"), p.get("value"))):
            bad.append(f"pass {k} missing or not finite")
    g = rec.get("gram") or {}
    if not g or any(not all(math.isfinite(float(v)) for v in t.values()) for t in g.values()):
        bad.append("no finite per-tensor Gram")
    if not rec.get("unchanged", {}).get("parameters_digest_equal"):
        bad.append("the parameters' digest moved during the batch")
    return bad


def completion_problems(out: Path) -> dict:
    """The secured ``out`` -> {what: why unfinished}; empty = complete."""
    d = design()
    bad = {}
    rep = Path(out) / "v3_mse_diag" / "report.json"
    r = read_json(rep) if rep.is_file() else {}
    if r.get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    if not (Path(out) / "report.json").is_file():
        bad["session_report"] = "no session-level report.json (the runner's teardown gate reads it)"
    if not r.get("unchanged", {}).get("init_file_sha256_equal") or not r.get("unchanged", {}).get("no_optimizer_step"):
        bad["unchanged"] = "the init's bytes or the no-step guard are not confirmed"
    for s in d["diagnostic"]["batches"]["steps"]:
        p = records_dir(out) / f"step_{s:05d}.json"
        probs = step_problems(read_json(p) if p.is_file() else None, s, d)
        if probs:
            bad[f"step:{s}"] = probs
    if not (Path(out) / "v3_mse_diag" / "formal_estimate.json").is_file():
        bad["formal_estimate"] = "no formal-training time and memory measurement"
    return bad


# ---- the analysis ($0, dev box) ----------------------------------------------------------------------------------

def category(name: str) -> str:
    for c, keys in CATEGORIES:
        if any(k in name for k in keys):
            return c
    return "other"


def block_of(name: str) -> int | None:
    if name.startswith("model.layers."):
        return int(name.split(".")[2])
    return None


def _sum(gram: dict, names, key: str) -> float:
    return float(sum(gram[n][key] for n in names))


def gram_group(gram: dict, names) -> dict:
    """The Gram entries of a parameter group (sums over its tensors): squared norms and inner products."""
    keys = next(iter(gram.values())).keys()
    return {k: _sum(gram, names, k) for k in keys}


class NonFiniteStatistic(ValueError):
    """A gradient entry that is not finite: a real numeric fault, never an undefined statistic (2026-12-11)."""


def rho_cos(g: dict, k: str) -> dict:
    """``rho = ||g_k|| / ||g_base||`` and ``C = <g_base, g_k> / (||g_base|| ||g_k||)`` from a group's Gram.

    A statistic whose denominator is a zero norm is UNDEFINED: ``None`` with ``reason`` (``zero_auxiliary_gradient``
    -- e.g. the final norm, which the hidden-state term, read before the final norm, never reaches --, or
    ``zero_base_gradient``). A non-finite Gram entry is a numeric fault, refused (`NonFiniteStatistic`). Before
    2026-12-11 both were written as a bare NaN, which is not JSON."""
    bb, kk, bk = g["base.base"], g[f"{k}.{k}"], g[f"base.{k}"]
    if not all(math.isfinite(float(x)) for x in (bb, kk, bk)):
        raise NonFiniteStatistic(f"a non-finite Gram entry for {k}: {bb}, {kk}, {bk}")
    out = {"rho": math.sqrt(kk / bb) if bb > 0 else None, "cos": bk / math.sqrt(bb * kk) if bb > 0 and kk > 0 else None,
           "norm_base": math.sqrt(bb), "norm_aux": math.sqrt(kk)}
    if out["rho"] is None or out["cos"] is None:
        out["reason"] = "zero_base_gradient" if bb <= 0 else "zero_auxiliary_gradient"
    return out


def lam_effect(rho: float, c: float, lam: float) -> dict:
    """``||lam g_k|| / ||g_base||`` and ``cos(g_base, g_base + lam g_k)`` from rho and C (no extra backward)."""
    x = lam * rho
    return {"ratio": x, "cos_with_base": (1 + x * c) / math.sqrt(1 + 2 * x * c + x * x)}


def _q(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def _summ(xs) -> dict:
    """median / mean / min / max / n over the defined values; an undefined one (``None``) is COUNTED
    (``undefined``), never dropped silently; a non-finite number is refused (`NonFiniteStatistic`)."""
    vals, undefined = [], 0
    for x in xs:
        if x is None:
            undefined += 1
            continue
        if not math.isfinite(float(x)):
            raise NonFiniteStatistic(f"a non-finite statistic {x}")
        vals.append(float(x))
    out = ({"median": statistics.median(vals), "mean": statistics.fmean(vals), "min": min(vals), "max": max(vals),
            "n": len(vals)} if vals else {"median": None, "n": 0})
    if undefined:
        out["undefined"] = undefined
    return out


def _summ_stat(rows: list[dict], key: str) -> dict:
    """`_summ` of one statistic of `rho_cos` rows, with the reasons its undefined values carry."""
    out = _summ([r.get(key) for r in rows])
    reasons = sorted({r["reason"] for r in rows if r.get(key) is None and r.get("reason")})
    if reasons:
        out["reason"] = reasons[0] if len(reasons) == 1 else reasons
    return out


def analyze(store_out: Path) -> dict:
    """Every table of the report from the secured records ($0): see the module docstring of `v3_mse_driver`."""
    import numpy as np
    d = design()
    sch = d["schedule"]
    calls = {int(k): v for k, v in sch["calls"].items()}
    longest = sch["longest_block"]["block"]
    recs = [read_json(records_dir(store_out) / f"step_{s:05d}.json") for s in d["diagnostic"]["batches"]["steps"]]
    ks = [SHORT[e] for e in ERRORS]

    # -- gradients: whole model, blocks, categories, call counts
    per_batch = []
    for r in recs:
        g = r["gram"]
        names = list(g)
        whole = gram_group(g, names)
        row = {"step": r["step"], "whole": {k: rho_cos(whole, k) for k in ks}, "blocks": {}, "categories": {},
               "by_calls": {}, "shares": {}}
        blocks = sorted({block_of(n) for n in names if block_of(n) is not None})
        for b in blocks:
            gb = gram_group(g, [n for n in names if block_of(n) == b])
            row["blocks"][b] = {k: rho_cos(gb, k) for k in ks}
            row["blocks"][b]["share"] = {k: gb[f"{k}.{k}"] / whole[f"{k}.{k}"] for k in ("base",) + tuple(ks)}
        for c in sorted({category(n) for n in names}):
            gc = gram_group(g, [n for n in names if category(n) == c])
            row["categories"][c] = {k: rho_cos(gc, k) for k in ks}
            row["categories"][c]["share"] = {k: (gc[f"{k}.{k}"] / whole[f"{k}.{k}"] if whole[f"{k}.{k}"] else None)
                                             for k in ("base",) + tuple(ks)}
        for n_calls in sorted(set(calls.values())):
            gn = gram_group(g, [n for n in names if block_of(n) is not None and calls[block_of(n)] == n_calls])
            row["by_calls"][n_calls] = {k: rho_cos(gn, k) for k in ks}
        row["cross"] = {f"{a}.{b}": whole[f"{a}.{b}"] / math.sqrt(whole[f"{a}.{a}"] * whole[f"{b}.{b}"])
                        for a, b in (("raw", "layer"), ("layer", "token")) if f"{a}.{b}" in whole}
        per_batch.append(row)

    def over(fn):
        return _summ([fn(x) for x in per_batch])

    def stat(fn, key):
        return _summ_stat([fn(x) for x in per_batch], key)

    grad = {"whole": {k: {"rho": stat(lambda x, k=k: x["whole"][k], "rho"),
                          "cos": stat(lambda x, k=k: x["whole"][k], "cos"),
                          "norm_aux": over(lambda x, k=k: x["whole"][k]["norm_aux"])} for k in ks},
            "norm_base": over(lambda x: x["whole"]["raw"]["norm_base"]),
            "cross_cos": {c: over(lambda x, c=c: x["cross"].get(c)) for c in ("raw.layer", "layer.token")},
            "blocks": {}, "categories": {}, "by_calls": {}}
    blocks = sorted(per_batch[0]["blocks"])
    for b in blocks:
        grad["blocks"][b] = {"calls": calls[b], "teacher_layer_1based": sch["spans"][b][0] + 1,
                             **{k: {"rho": stat(lambda x, b=b, k=k: x["blocks"][b][k], "rho"),
                                    "cos": stat(lambda x, b=b, k=k: x["blocks"][b][k], "cos"),
                                    "share": over(lambda x, b=b, k=k: x["blocks"][b]["share"][k])} for k in ks},
                             "base_share": over(lambda x, b=b: x["blocks"][b]["share"]["base"])}
    for c in per_batch[0]["categories"]:
        grad["categories"][c] = {k: {"rho": stat(lambda x, c=c, k=k: x["categories"][c][k], "rho"),
                                     "cos": stat(lambda x, c=c, k=k: x["categories"][c][k], "cos"),
                                     "share": over(lambda x, c=c, k=k: x["categories"][c]["share"][k])} for k in ks}
    for n in per_batch[0]["by_calls"]:
        grad["by_calls"][n] = {"blocks": [b for b in blocks if calls[b] == n],
                               **{k: {"rho": stat(lambda x, n=n, k=k: x["by_calls"][n][k], "rho"),
                                      "cos": stat(lambda x, n=n, k=k: x["by_calls"][n][k], "cos")} for k in ks}}
    #: descriptive only: does a block's alignment fall with its number of calls (Spearman over the 16 blocks)
    grad["cos_vs_calls_spearman"] = {k: _spearman([calls[b] for b in blocks],
                                                  [grad["blocks"][b][k]["cos"]["median"] for b in blocks]) for k in ks}
    grad["largest_block_share"] = {k: max(((b, grad["blocks"][b][k]["share"]["median"]) for b in blocks),
                                          key=lambda t: t[1]) for k in ks}
    grad["longest_block_share"] = {k: grad["blocks"][longest][k]["share"]["median"] for k in ks}
    grad["longest_block_share"]["base"] = grad["blocks"][longest]["base_share"]["median"]

    # -- lambda
    lam = {}
    for k in ks:
        tab = {}
        for L in LAMBDAS:
            eff = [lam_effect(x["whole"][k]["rho"], x["whole"][k]["cos"], L) for x in per_batch]
            tab[str(L)] = {"ratio": _summ([e["ratio"] for e in eff]), "cos_with_base": _summ([e["cos_with_base"]
                                                                                             for e in eff])}
        targets = {str(t): _summ([t / x["whole"][k]["rho"] for x in per_batch]) for t in TARGET_RATIOS}
        lam[k] = {"grid": tab, "lambda_for_ratio": targets}

    # -- longest block's decomposition by logical-layer term
    dec = {}
    for k in ks:
        terms = {}
        for r in recs:
            for t in (r.get("longest_block") or {}).get(k, {}).get("terms", []):
                terms.setdefault(t["logical_layer"], []).append(t)
        dec[k] = {str(l): {"direct_call": v[0]["direct_call"],
                           "share_of_aux": _summ([t["share_of_total"] for t in v]),
                           "cos_with_base": _summ([t["cos_with_base"] for t in v]),
                           "norm_ratio_to_base": _summ([t["norm_ratio_to_base"] for t in v])}
                  for l, v in sorted(terms.items())}
        dec[k + "_consistency"] = _summ([(r.get("longest_block") or {}).get(k, {}).get("sum_vs_pass_rel_error")
                                         for r in recs])

    # -- hidden states, losses, concentration (rows.npz)
    states = rows_analysis(np.load(Path(store_out) / "v3_mse_diag" / "rows.npz"), sch, recs)
    fe = read_json(Path(store_out) / "v3_mse_diag" / "formal_estimate.json")
    #: the longest block's trainable parameters x 4 bytes x 4 copies (base, raw, layer, token) the driver kept
    h, f, nq, nkv, hd = 2560, 9728, 32, 8, 128
    block_params = h * nq * hd + 2 * h * nkv * hd + nq * hd * h + 2 * hd + 3 * h * f + 2 * h
    fe = {**fe, "projection": formal_projection(fe, 4 * 4 * block_params)}
    return {"schema": "aadistill.stage1.depth_recurrence.v3_mse_diagnostic/v1", "design_sha256": sha256_file(DESIGN),
            "batches": [{"step": r["step"], "block_indices": r["batch"]["block_indices"],
                         "kd_rows": r["batch"]["kd_total"], "ce_rows": r["batch"]["ce_total"],
                         "values": {k: r["passes"][k]["value"] for k in ("base",) + tuple(ks)},
                         "ce_kd_equal_across_passes": r["batch"].get("ce_kd_equal_across_passes")} for r in recs],
            "gradients": grad, "per_batch": per_batch, "lambda": lam, "longest_block": dec, "states": states,
            "formal_estimate": fe, "authorizes": "nothing"}


#: V2-D's measured training session (36 logical layers on 16 blocks, R's recipe, one L40S, 9,701 steps, both evaluation
#: modes): dmr1_loop_train_20261129_142639 evidence/report.json :: units.*.train_seconds / telemetry and
#: closeout/outcome.json :: money
V2D = {"train_seconds": 80931.0, "steps": 9701, "median_step_seconds": 8.17, "peak_allocated_gib": 39.49,
       "peak_reserved_gib": 41.94, "elapsed_minutes": 1454.68, "all_in_usd": 26.9245, "price_per_hour": 1.09,
       "disk_gb": 150}


def formal_projection(fe: dict, block_slice_bytes: int) -> dict:
    """The formal single-seed recovery per candidate, from the measured combined passes (with AdamW-sized state
    buffers): each candidate's step time relative to the base pass on the same pod, applied to V2-D's measured
    seconds per step; V2-D's non-training minutes (setup, evaluation in both modes, closeout) unchanged; its price
    and container disk. The measured peak includes ``block_slice_bytes`` the diagnostic alone held (the longest
    block's four gradient copies), subtracted for the formal peak."""
    base = statistics.fmean(x["seconds"] for x in fe["passes"]["base"])
    other_min = V2D["elapsed_minutes"] - V2D["train_seconds"] / 60
    out = {"basis": "V2D x (candidate pass / base pass on this pod); peak minus the diagnostic-only gradient copies",
           "v2d": V2D, "base_pass_seconds": base, "diagnostic_only_bytes": block_slice_bytes}
    for k in ("base",) + tuple(SHORT[e] for e in ERRORS):
        ps = fe["passes"][k]
        sec = statistics.fmean(x["seconds"] for x in ps)
        ratio = sec / base
        step_s = V2D["train_seconds"] / V2D["steps"] * ratio
        minutes = step_s * V2D["steps"] / 60 + other_min
        gpu = minutes / 60 * V2D["price_per_hour"]
        disk = V2D["disk_gb"] * 0.1 * minutes / (60 * 24 * 30.4167)
        #: a CPU run (the tests) has no device memory to read
        peaks = [x["memory"].get("peak_allocated_gib") for x in ps if x["memory"].get("peak_allocated_gib") is not None]
        peaks_r = [x["memory"].get("peak_reserved_gib") for x in ps if x["memory"].get("peak_reserved_gib") is not None]
        peak = max(peaks) if peaks else None
        peak_r = max(peaks_r) if peaks_r else None
        out[k] = {"pass_seconds": sec, "ratio_to_base": ratio, "projected_step_seconds": step_s,
                  "projected_minutes": minutes, "projected_usd": gpu + disk,
                  "measured_peak_allocated_gib": peak, "measured_peak_reserved_gib": peak_r,
                  "formal_peak_allocated_gib_est": None if peak is None else peak - block_slice_bytes / 2 ** 30,
                  "formal_peak_reserved_gib_est": None if peak_r is None else peak_r - block_slice_bytes / 2 ** 30,
                  "device_total_gib": ps[0]["memory"].get("device_total_gib")}
    return out


def _spearman(x, y):
    import numpy as np
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(float)
    #: average ranks for ties
    for arr, src in ((rx, x), (ry, y)):
        src = np.asarray(src, dtype=float)
        for v in np.unique(src):
            m = src == v
            arr[m] = arr[m].mean()
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c)


def _quantiles(a) -> dict:
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    q = np.quantile(a, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {"mean": float(a.mean()), "median": float(q[2]), "p1": float(q[0]), "p5": float(q[1]), "p95": float(q[3]),
            "p99": float(q[4]), "min": float(a.min()), "max": float(a.max())}


def _top_share(x, fracs=(0.001, 0.01, 0.05)) -> dict:
    import numpy as np
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())[::-1]
    tot = x.sum()
    return {str(f): float(x[: max(1, int(math.ceil(f * x.size)))].sum() / tot) if tot > 0 else None for f in fracs}


def rows_analysis(z, sch: dict, recs: list[dict]) -> dict:
    """Per logical layer: the teacher's and student's norms, the norm ratio, the cosine, each candidate's term and its
    share; the concentration of each candidate over (layer, row) terms and over rows; the large- and small-energy
    rows; the hidden-state gradient each row receives (``||dL/ds||``, the local gradient)."""
    import numpy as np
    s2, h2, d2, sh = (z[k].astype(np.float64) for k in ("s2", "h2", "d2", "sh"))
    step = z["step"]
    n, L = h2.shape
    H = int(z["width"])
    # each batch's normalizers: |M| (its KD rows) and E_l (its layer energies)
    terms = {"raw": np.zeros_like(d2), "layer": np.zeros_like(d2), "token": np.zeros_like(d2)}
    grads = {"raw": np.zeros_like(d2), "layer": np.zeros_like(d2), "token": np.zeros_like(d2)}
    for s in np.unique(step):
        m = step == s
        M = int(m.sum())
        E = h2[m].sum(0)
        terms["raw"][m] = d2[m] / (L * M * H)
        terms["layer"][m] = d2[m] / (L * E[None, :])
        terms["token"][m] = d2[m] / (L * M * h2[m])
        dn = np.sqrt(d2[m])
        grads["raw"][m] = 2 * dn / (L * M * H)
        grads["layer"][m] = 2 * dn / (L * E[None, :])
        grads["token"][m] = 2 * dn / (L * M * h2[m])
    nb = len(np.unique(step))
    #: each batch's loss is the sum of its terms; pooled over the batches as their mean
    loss = {k: float(v.sum() / nb) for k, v in terms.items()}
    by_step = {k: {int(s): float(v[step == s].sum()) for s in np.unique(step)} for k, v in terms.items()}
    check = {}
    for r in recs:
        for k in terms:
            got = r["passes"][k]["value"]
            check.setdefault(k, []).append(abs(by_step[k][r["step"]] - got) / abs(got))
    cos = sh / np.sqrt(np.maximum(s2 * h2, np.finfo(np.float64).tiny))
    layers = []
    for l in range(L):
        layers.append({
            "logical_layer": l, "teacher_layer_1based": l + 1, "block": sch["layer_to_block"][l],
            "teacher_norm": _quantiles(np.sqrt(h2[:, l])), "student_norm": _quantiles(np.sqrt(s2[:, l])),
            "teacher_energy": _quantiles(h2[:, l]),
            "norm_ratio": _quantiles(np.sqrt(s2[:, l]) / np.sqrt(h2[:, l])),
            "cosine": _quantiles(cos[:, l]),
            "terms": {k: float(terms[k][:, l].sum() / nb) for k in terms},
            "share": {k: float(terms[k][:, l].sum() / terms[k].sum()) for k in terms},
            "top1pct_energy_rows_share": {k: _share_mask(terms[k][:, l], h2[:, l] >= np.quantile(h2[:, l], 0.99))
                                          for k in terms},
            "bottom1pct_energy_rows_share": {k: _share_mask(terms[k][:, l], h2[:, l] <= np.quantile(h2[:, l], 0.01))
                                             for k in terms}})
    conc = {}
    for k in terms:
        per_step_cells = [_top_share(terms[k][step == s]) for s in np.unique(step)]
        per_step_rows = [_top_share(terms[k][step == s].sum(1)) for s in np.unique(step)]
        per_step_layers = [_top_share(terms[k][step == s].sum(0), fracs=(1 / L, 3 / L, 6 / L))
                           for s in np.unique(step)]
        conc[k] = {"layer_row_terms": {f: _summ([x[f] for x in per_step_cells]) for f in per_step_cells[0]},
                   "rows": {f: _summ([x[f] for x in per_step_rows]) for f in per_step_rows[0]},
                   "layers_top1_top3_top6": {f: _summ([x[f] for x in per_step_layers]) for f in per_step_layers[0]},
                   "local_gradient_rows": _top_share(grads[k].sum(1))}
    # large-energy rows: top 1% of a layer's teacher energy at least at half the layers
    hi = h2 >= np.quantile(h2, 0.99, axis=0)[None, :]
    lo = h2 <= np.quantile(h2, 0.01, axis=0)[None, :]
    massive = hi.sum(1) >= L // 2
    tok = z["token"]
    pos = z["position"]
    extreme = {
        "rows": int(n), "massive_rows": int(massive.sum()),
        "massive_rows_positions": _counts(pos[massive]), "massive_rows_tokens": _counts(tok[massive]),
        "share_of_loss_top1pct_energy_cells": {k: _share_mask(terms[k], hi) for k in terms},
        "share_of_loss_bottom1pct_energy_cells": {k: _share_mask(terms[k], lo) for k in terms},
        "share_of_local_gradient_top1pct_energy_cells": {k: _share_mask(grads[k], hi) for k in terms},
        "share_of_local_gradient_bottom1pct_energy_cells": {k: _share_mask(grads[k], lo) for k in terms},
        "share_of_loss_massive_rows": {k: _share_mask(terms[k], massive[:, None] & np.ones_like(hi)) for k in terms},
        "min_teacher_energy": float(h2.min()), "max_teacher_energy": float(h2.max()),
        "energy_span_by_layer_max_over_min": float((h2.max(0) / h2.min(0)).max())}
    # the massive rows' share of each layer's batch energy and squared error, and each candidate's per-layer term's
    # variation across the batches (the per-layer denominators of ``layer`` are batch sums)
    S = np.unique(step)
    per_layer_massive = []
    for l in range(L):
        es = [_ratio(h2[(step == s) & massive, l].sum(), h2[step == s, l].sum()) for s in S]
        ds = [_ratio(d2[(step == s) & massive, l].sum(), d2[step == s, l].sum()) for s in S]
        per_layer_massive.append({"logical_layer": l, "energy_share": _summ(es), "sq_error_share": _summ(ds)})
    t_layer = np.array([[d2[step == s, l].sum() / h2[step == s, l].sum() for l in range(L)] for s in S])
    t_token = np.array([[(d2[step == s, l] / h2[step == s, l]).mean() for l in range(L)] for s in S])
    t_raw = np.array([[d2[step == s, l].mean() / H for l in range(L)] for s in S])
    t_layer_wo = np.array([[d2[(step == s) & ~massive, l].sum() / h2[(step == s) & ~massive, l].sum()
                            for l in range(L)] for s in S])
    #: a layer whose term is 0 in every batch has no coefficient of variation: null, counted, never NaN
    cv = {k: [_ratio(sd, mu) for sd, mu in zip(v.std(0), v.mean(0))]
          for k, v in (("raw", t_raw), ("layer", t_layer), ("token", t_token))}
    batch_variation = {"per_layer_term_cv_across_batches": cv,
                       "median_cv_layers_1_35": {k: _median_defined(v[1:]) for k, v in cv.items()},
                       "median_cv_layers_16_24": {k: _median_defined(v[16:25]) for k, v in cv.items()},
                       "layer_term_mean_with_massive_rows": t_layer.mean(0).tolist(),
                       "layer_term_mean_without_massive_rows": t_layer_wo.mean(0).tolist()}
    first_vs_last = {"teacher_norm_mean_layer1": float(np.sqrt(h2[:, 0]).mean()),
                     "teacher_norm_mean_last": float(np.sqrt(h2[:, -1]).mean()),
                     "ratio_last_over_first": float(np.sqrt(h2[:, -1]).mean() / np.sqrt(h2[:, 0]).mean())}
    return {"rows": int(n), "layers": layers, "loss": loss, "loss_by_step": by_step,
            "massive_rows_by_layer": per_layer_massive, "batch_variation": batch_variation,
            "rows_vs_trainer_rel_error": {k: _summ(v) for k, v in check.items()},
            "concentration": conc, "extreme": extreme, "teacher_norm_first_vs_last": first_vs_last}


def _ratio(a, b):
    """``a / b`` as a float; ``None`` when ``b`` is 0 (undefined, e.g. a layer with no error at all); a non-finite
    operand is a numeric fault (`NonFiniteStatistic`)."""
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise NonFiniteStatistic(f"a non-finite operand {a} / {b}")
    return a / b if b != 0 else None


def _median_defined(xs):
    vals = [float(x) for x in xs if x is not None]
    return statistics.median(vals) if vals else None


def _share_mask(x, mask) -> float:
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    m = np.broadcast_to(np.asarray(mask), x.shape)
    t = x.sum()
    return float(x[m].sum() / t) if t > 0 else None


def _counts(a, top=8) -> list:
    import collections
    return [[int(k), int(v)] for k, v in collections.Counter(a.tolist()).most_common(top)]


# ---- the proposal ($0) ----------------------------------------------------------------------------------------------

PROPOSAL = REPO / "logs/stages/stage-1/depth_recurrence/plans/proposal_v3_mse_diag.json"
AUTHORIZED = {"per_session_hard_cap_usd": 3.00, "ceiling_usd": 5.00, "teardown_reserve_usd": 1.00,
              "project_cap_usd": 1350.0,
              "decision": ("maintainer 2026-12-11: V3-MSE-R's pre-training gradient diagnostic only (R's untrained init "
                           "on 36 logical layers, the real teacher and training batches; CE + KD against raw / "
                           "layer-normalized / token-normalized hidden-state MSE; no optimizer step, no formal training, "
                           "no eval-set-1): one L40S preferred, any datacenter, no network volume; single session hard "
                           "cap $3.00; every attempt together $5.00; $1.00 closeout reserve; $6.00 in all; project cap "
                           "stays $1,350; no top-up, no raise, no closed grant's remainder; an A100 only after a "
                           "reported, measured L40S out-of-memory")}
#: measured on the same chain: V2-D's training step (36 logical layers, R's recipe, L40S; median of 970 logged steps,
#: dmr1_loop_train_20261129_142639 evidence/report.json :: telemetry) and the relay's download rate (DMS proposal)
MEASURED_STEP_S = 8.17
MEASURED_RELAY_BYTES_PER_S = 386e6
PASSES_PER_BATCH = 7.0       #: statistics (~0.5) + 4 gradient passes + the decomposition (~2.5 pass-equivalents)


def _launcher_check(driver_minutes: float, cap_usd: float, price: float | None = None) -> dict:
    from types import SimpleNamespace
    from shared import study_engineering as SE
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget.proposal import MAX_PRICE
    price = float(price or MAX_PRICE)
    lspec = L.launch_spec(KIND, minutes=driver_minutes)
    spec = SE.session_spec(L.STUDY, lspec, SimpleNamespace(run_id="price_check", dry_run=True), REPO)
    plan = spec.budget.plan(price_per_hour=price, authorized_usd=10 ** 6)
    b = SE.all_in(plan, price, lspec.disk_gb, cap_usd)
    return {"driver_minutes": driver_minutes, "setup_minutes": lspec.setup_minutes, "transfer_minutes": 5.0,
            "contingency_fraction": lspec.contingency_fraction, "expected_minutes": round(plan.expected_minutes, 2),
            "soft_stop_minutes": round(plan.soft_stop_minutes, 2),
            "hard_terminate_minutes": round(plan.hard_terminate_minutes, 2), "all_in": b,
            "within_cap": b["all_in_usd"] <= cap_usd,
            "note": "the watchdog kills the pod at the hard deadline; the precheck refuses a launch whose all-in bound "
                    "exceeds the granted cap; the driver stops itself before a batch it cannot finish (STOPPED_DEADLINE)"}


def proposal_terms(cap_usd: float = 3.00) -> dict:
    """Expected: the relay's median rate for R's init and the pack, V2-D's measured step for one gradient pass,
    seven pass-equivalents per batch, eight batches, the formal-training estimate's eight passes. Bound: 1.5 x the
    compute + every byte at 10 MB/s + 10 min, never above what the granted cap's all-in bound admits."""
    from stages.depth_merge import proposal as DP
    unit = read_json(R_PLAN)["units"][0]
    init_b = sum(int(v) for v in unit["initialization"]["relay"]["bytes"].values())
    pack_b = 321012486 + 2537 + 13776445
    batch_min = PASSES_PER_BATCH * MEASURED_STEP_S / 60
    parts = {"fetch": round((init_b + pack_b) / MEASURED_RELAY_BYTES_PER_S / 60, 2),
             "teacher_bytes_and_loads": 2.5, "parameter_digests": 1.0,
             "batches": round(N_BATCHES * batch_min, 2), "formal_estimate": round(8 * MEASURED_STEP_S * 1.1 / 60, 2),
             "rows_and_report": 0.5}
    e = sum(parts.values())
    compute = e - parts["fetch"]
    rule = 1.5 * compute + (init_b + pack_b) / 10e6 / 60 + 10
    b = round(rule, 1)
    lc = _launcher_check(b, cap_usd)
    while not lc["within_cap"]:
        b = round(b - 1.0, 1)
        lc = _launcher_check(b, cap_usd)
    rate = DP.sob1_proposal().rate(DP.cost_model())
    return {"what": ("V3-MSE-R's pre-training gradient diagnostic: R's untrained init on 36 logical layers and the "
                     "teacher, eight batches of R's seed-20260726 stream; per batch the hidden-state statistics, CE + "
                     "KD's gradient and each candidate's (raw, layer, token), the longest block's per-term "
                     "decomposition; then the formal-training time and memory estimate; no optimizer step"),
            "bytes": {"r_init": init_b, "pack": pack_b}, "measured": {"v2d_step_seconds": MEASURED_STEP_S,
                                                                     "relay_bytes_per_s": MEASURED_RELAY_BYTES_PER_S},
            "parts_minutes_expected": parts, "driver_minutes_expected": round(e, 1),
            "bound_rule": "1.5 x the compute + every byte at 10 MB/s + 10 min, capped by the granted cap's all-in bound",
            "rule_minutes": round(rule, 1), "driver_minutes": b,
            "expected_usd": round((e + 25.0 + 5.0 + 5.0) / 60 * rate, 2),
            "per_session_hard_cap_usd": cap_usd, "launcher": lc}


def proposal_doc(position: dict) -> dict:
    from stages.depth_merge import proposal as DP
    terms = proposal_terms(AUTHORIZED["per_session_hard_cap_usd"])
    cap, ceiling = AUTHORIZED["per_session_hard_cap_usd"], AUTHORIZED["ceiling_usd"]
    block = {k: terms[k] for k in ("driver_minutes", "expected_usd", "per_session_hard_cap_usd")}
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DMR1-R", "status": "proposed", "kind": KIND,
            "recorded_utc": position["read_utc"][:10], "design_sha256": sha256_file(DESIGN),
            "scope": ("V3-MSE-R's pre-training gradient diagnostic only (v3_mse_diag): no optimizer step, no formal "
                      "training, no eval-set-1, no V3-MSE-Mix, V2-R or second seed"),
            "ceiling_usd": ceiling, "per_session_hard_cap_usd": cap, "teardown_reserve_usd": AUTHORIZED["teardown_reserve_usd"],
            "kinds": {KIND: block}, "gpus": {"NVIDIA L40S": 1.11}, "gpu_count_max": 1,
            "hardware": "one NVIDIA L40S, secure cloud, at most $1.11/h, any datacenter, container disk, no network volume",
            "usd_per_hour_all_in": round(DP.sob1_proposal().rate(DP.cost_model()), 4),
            "project_cumulative_cap_usd": position["project_cap_usd"], "position_at_proposal": position,
            "terms": terms,
            "money_rules": {"own_envelope": "its own grant; the envelope counts only this kind's runs; no closed grant's "
                                            "remainder funds anything here",
                            "cumulative": "every attempt of the kind inside the one $5.00 ceiling: a resume restores the "
                                          "secured batches, so a later attempt's cap is what earlier ones leave",
                            "balance": "the provider balance covers the hard cap plus the reserve at issue and at launch",
                            "teardown_reserve": "$1.00, held outside the ceiling, never issued"},
            "authorized_terms": AUTHORIZED,
            "authorizes": "nothing: a proposal; the grant is the maintainer's", "decision": "PENDING",
            "granted_by": "nobody"}


def write_proposal() -> dict:
    from shared import study_engineering as SE
    pos = SE.live_position(REPO)
    position = {"read_utc": pos.get("fetched_utc"), "committed_usd": pos["committed_usd"],
                "project_cap_usd": pos["project_cap_usd"], "project_remaining_usd": pos["project_remaining_usd"],
                "balance_usd": pos["balance_usd"], "pods": pos.get("pods"), "volumes": pos.get("volumes"),
                "spend_per_hour": pos.get("spend_per_hour"),
                "note": "one live reading of the ledger (SE.live_position) for the cap and the balance"}
    doc = proposal_doc(position)
    need = AUTHORIZED["ceiling_usd"] + AUTHORIZED["teardown_reserve_usd"]
    doc["fits"] = {"need_usd": need, "project_remaining_usd": position["project_remaining_usd"],
                   "project_fits": need <= float(position["project_remaining_usd"]) + 1e-9,
                   "balance_usd": position["balance_usd"],
                   "balance_fits": need <= float(position["balance_usd"] or 0) + 1e-9}
    PROPOSAL.parent.mkdir(parents=True, exist_ok=True)
    PROPOSAL.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


# ---- CLI ------------------------------------------------------------------------------------------------------------

#: the 2026-12-11 correction of the result file (maintainer review of 6aef60c2): the file that commit wrote held 24 bare
#: NaN -- the final norm's cosine with each candidate term, 3 terms x 8 batches -- which is not JSON. The sealed run
#: evidence (runs/v3_mse_diag_20261211_101527/evidence, the dev box's store) is unchanged; the original file stays in git
#: at that commit (its sha256 below); this file is re-derived from the same sealed evidence by the corrected analysis.
RESULT_CORRECTION = {
    "corrected_utc": "2026-12-11",
    "original": {"commit": "6aef60c2", "path": "logs/stages/stage-1/depth_recurrence/results/v3_mse_diagnostic.json",
                 "sha256": "f67c9788772729eedacd6336de245fd63766d636fd5149d9fbe246ab022aacae"},
    "what": "24 bare NaN (gradients.per_batch[*].categories.final_norm.{raw,layer,token}.cos, 3 terms x 8 batches) "
            "were not JSON. The final norm gets no hidden-state gradient (every term reads the residual stream before "
            "the final norm), so its cosine is UNDEFINED: written now as null with reason zero_auxiliary_gradient, and "
            "the summaries count undefined values (undefined: n) instead of dropping them; a non-finite gradient entry "
            "would be refused as a numeric fault (NonFiniteStatistic), never written",
    "unchanged": "every defined number: the corrected analysis reads the same sealed records; the re-derivation is "
                 "compared value by value with the original (tests/test_v3_mse.py)",
    "serialization": "json.dumps(allow_nan=False): a bare NaN or Infinity can no longer be written"}


def result_text(res: dict) -> str:
    """The result file's exact text: strict JSON (``allow_nan=False``) with the correction record."""
    return json.dumps({**res, "correction": RESULT_CORRECTION}, indent=1, allow_nan=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("design")
    s.add_argument("--write", action="store_true")
    s = sub.add_parser("config")
    s.add_argument("--write", action="store_true")
    sub.add_parser("check")
    s = sub.add_parser("proposal")
    s.add_argument("--write", action="store_true")
    s = sub.add_parser("analyze")
    s.add_argument("--store", required=True)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("design", "config"):
        if a.write:
            d = write_design()
            print(json.dumps({"design": rel(DESIGN), "sha256": sha256_file(DESIGN),
                              "recurrent_config_sha256": d["configs"]["recurrent"]["sha256"],
                              "execution_digest": d["initialization"]["execution_digest"]}, indent=1))
            return 0
        probs = design_problems()
        print(json.dumps({"problems": probs}, indent=1))
        return 1 if probs else 0
    if a.cmd == "check":
        probs = design_problems()
        print(json.dumps({"problems": probs, "schedule": schedule()["table_1based"]}, indent=1))
        return 1 if probs else 0
    if a.cmd == "proposal":
        if a.write:
            doc = write_proposal()
        else:
            doc = {"terms": proposal_terms()}
        print(json.dumps({k: doc.get(k) for k in ("kinds", "fits", "terms")}, indent=1, default=str)[:4000])
        return 0
    res = analyze(Path(a.store))
    text = result_text(res)
    if a.write:
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(text)
    elif a.check:
        same = RESULT.is_file() and RESULT.read_text() == text
        print("the committed result is the re-derivation" if same else "REFUSED: the committed result is not the "
              "re-derivation")
        return 0 if same else 1
    print(json.dumps({"loss": res["states"]["loss"], "whole": res["gradients"]["whole"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
