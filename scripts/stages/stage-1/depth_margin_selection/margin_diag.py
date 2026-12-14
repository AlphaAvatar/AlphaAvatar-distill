#!/usr/bin/env python3
"""The margin-retention diagnostic (maintainer 2026-12-11; session kind ``dms_margin_diag``): R's real-response
preference margin J, its parts P and Q and the preference coverage A_pref of three recovered students and their two
untrained inits, on depth_margin_selection's frozen 558 pairs, with the selection's own scorer.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/margin_diag.py {design|check|compare} [--write] [--evidence DIR]

* ``design [--write]``: the registered design (``configs/.../margin_diag_design.json``), derived from the records it
  names (every model's relay record and hashes, the inits' recorded readings, the materialization the selection
  recorded); nothing typed.
* ``check``: $0 on the dev box -- the data contract and the materialization against the recorded one, every model
  record against the design.
* ``compare [--write]``: the analysis of a COMPLETE session's secured records -> ``results/margin_diagnostic.json``.

**A post-hoc diagnostic.** It measures; it selects nothing, redefines nothing (the selection's metric, pairs, weights,
packing and scorer are reused as registered), never reads eval-set-1 to adjust anything, and authorizes nothing. The
accuracies it prints beside J are eval-set-1's recorded results, read only to be shown in the same table.

Definitions (the selection's, `design.json :: objective`): ``s(y|x)`` is the mean token log-probability of a response
over its scored positions (length-normalised per response); ``P = Σ_i w_i s(y_i^+|x_i)``, ``Q = Σ_i w_i s(y_i^-|x_i)``,
``J = P - Q`` at the frozen full-set weights (Σ w_i = 1). ``A_pref = Σ_i w_i 1[s_i^+ > s_i^-] / Σ_i w_i`` is a
preference coverage on these fixed pairs: never an eval-set-1 accuracy.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection.common import ARM_REAL, LOGS, DMSError, rel, sha256_file  # noqa: E402

KIND = "dms_margin_diag"
ARM_MIX = "depth_margin_mix"
SCHEMA = "aadistill.stage1.depth_margin_selection.margin_diagnostic/v1"
DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/margin_diag_design.json"
RESULT = LOGS / "results/margin_diagnostic.json"
#: the R seed-20260726 final's session input: a transfer copy of its dev-box bytes (its durable copy stays the dev box)
TRANSFER = LOGS / "storage/margin_diag_transfer.json"
MIX_RUN = "runs/dms_mix_select_20261208_204404/evidence"
#: the models, in the order the session measures them: the inits first (their recorded readings are the reproduction
#: gate, before any final is read), then the three finals
MODELS = (("R_init", ARM_REAL, "init", None), ("mix_init", ARM_MIX, "init", None),
          ("R_s20260726", ARM_REAL, "final", 20260726), ("R_s20260801", ARM_REAL, "final", 20260801),
          ("mix_s20260726", ARM_MIX, "final", 20260726))
FINALS_RECORD = {"R_s20260726": "storage/finals_depth_margin_real.json",
                 "R_s20260801": "storage/finals_depth_margin_real_s20260801.json",
                 "mix_s20260726": "storage/finals_depth_margin_mix.json"}
#: each init's standalone reading recorded by the v1.1-mix selection (same scorer, standalone bf16 model, L40S)
REFERENCE = {"R_init": (f"{MIX_RUN}/records/gates.json", ("reproduction", "standalone_R")),
             "mix_init": (f"{MIX_RUN}/selection_record.json", ("final", "J_standalone"))}
MATERIALIZATION = f"{MIX_RUN}/records/materialization.json"
READING_KEYS = ("J", "P", "Q", "A")
QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
#: the registered analysis' bootstrap (design.json :: analysis.statistic): 10,000 draws, seed 20261120, percentile 95%
BOOT_DRAWS, BOOT_SEED = 10_000, 20261120


def design() -> dict:
    return json.loads(DESIGN.read_text())


def _dig(doc: dict, path: tuple) -> dict:
    for k in path:
        doc = doc[k]
    return doc


# ---- the design: derived from the records it names ------------------------------------------------------------------

def source_of(key: str, arm: str, stage: str, root: Path = REPO) -> dict:
    """Where a model's bytes are and what they must hash to, read from its own record (repo-relative paths)."""
    logs = Path(root) / LOGS.relative_to(REPO)
    if stage == "init":
        p = logs / "inits" / arm / "init_record.json"
        r = json.loads(p.read_text())
        if r.get("status") != "COMPLETE":
            raise DMSError(f"{p} is not COMPLETE")
        ri = r["relay"]["init"]
        files = {k.removeprefix("init/"): v for k, v in ri["files_sha256"].items() if k.startswith("init/")}
        if files != r["checkpoint"]["files_sha256"] or not ri.get("verified"):
            raise DMSError(f"{p}: the relay copy is not the checkpoint the record names")
        return {"record": str(p.relative_to(root)), "record_sha256": sha256_file(p), "relay": ri["relay"],
                "prefix": f"{ri['prefix']}/init", "files_sha256": files,
                "bytes": {k.removeprefix("init/"): int(v) for k, v in ri["bytes"].items() if k.startswith("init/")},
                "artifact_digest": r["checkpoint"]["artifact_digest"],
                "num_parameters": int(r["checkpoint"]["num_parameters"])}
    p = logs / FINALS_RECORD[key]
    fr = json.loads(p.read_text())
    prod = next(iter(fr["products"].values()))
    if fr.get("status") != "COMPLETE" or not prod.get("verified"):
        raise DMSError(f"{p} is not a COMPLETE, verified finals record")
    out = {"record": str(p.relative_to(root)), "record_sha256": sha256_file(p), "files_sha256": prod["files_sha256"],
           "producer_run": prod["producer_run"], "kept_on": prod["kept_on"]}
    t = json.loads((Path(root) / TRANSFER.relative_to(REPO)).read_text())
    transfer = t.get("files_sha256") == prod["files_sha256"] and bool(t.get("verified"))
    #: relocated off the relay AFTER this design (a verified relocation, maintainer brief 2026-12-15): described by the
    #: relay copy its record still names, the source this closed design measured; never staged from it again
    later = (prod["kept_on"] != "relay" and not transfer and (prod.get("relocated") or {}).get("from") == "relay"
             and bool(prod.get("prefix")))
    if prod["kept_on"] == "relay" or later:
        out.update(relay=prod["relay"], prefix=prod["prefix"])
    else:                                       #: kept on the dev box: the session reads the registered transfer copy
        if not transfer:
            raise DMSError(f"{TRANSFER.name}: the transfer copy is not {key}'s registered final")
        out.update(relay=t["relay"], prefix=t["prefix"], transfer_record=str(TRANSFER.relative_to(REPO)),
                   transfer_record_sha256=sha256_file(Path(root) / TRANSFER.relative_to(REPO)), bytes=t["bytes"])
    clo = logs / "runs" / prod["producer_run"] / "closeout/session_completion.json"
    c = json.loads(clo.read_text())
    if c.get("status") != "COMPLETE":
        raise DMSError(f"{clo}: the producing session is not COMPLETE")
    out["training_closeout"] = {"path": str(clo.relative_to(root)), "sha256": sha256_file(clo), "status": c["status"]}
    return out


def reference_of(key: str, root: Path = REPO) -> dict | None:
    if key not in REFERENCE:
        return None
    path, where = REFERENCE[key]
    p = Path(root) / LOGS.relative_to(REPO) / path
    r = _dig(json.loads(p.read_text()), where)
    return {"path": str(p.relative_to(root)), "sha256": sha256_file(p), "at": " :: ".join(where),
            **{k: float(r[k]) for k in READING_KEYS}}


def design_doc(root: Path = REPO) -> dict:
    from stages.depth_margin_selection import mix as MX
    logs = Path(root) / LOGS.relative_to(REPO)
    mat = logs / MATERIALIZATION
    cons = MX.consistency()
    models = []
    for key, arm, stage, seed in MODELS:
        models.append({"key": key, "arm": arm, "stage": stage, "seed": seed, "source": source_of(key, arm, stage, root),
                       "reference_reading": reference_of(key, root)})
    return {
        "schema": "aadistill.stage1.depth_margin_selection.margin_diagnostic_design/v1", "kind": KIND,
        "status": "REGISTERED before any measurement of a recovered student",
        "decided_by": "maintainer brief 2026-12-11: a post-hoc diagnostic of margin retention through recovery "
                      "training, then v1.1-mix's closeout; R stays the Stage 1 depth baseline",
        "role": "post-hoc diagnostic only: it measures three recovered students and their two inits with the "
                "selection's own scorer on the selection's frozen pairs; it redefines no selection metric, selects "
                "nothing, never reads eval-set-1 to adjust a score or a rule, and authorizes nothing",
        "questions": [
            "Does the margin increment v1.1-mix gained at initialization (+0.013971 over R) survive full KD recovery?",
            "How do P, Q and J of R and v1.1-mix change from init to recovered student?",
            "Does a margin change come from the preferred responses' scores or from the dispreferred ones'?",
            "Do R's two training seeds differ in J the way they differ in eval-set-1 reasoning accuracy?",
            "Can J improve while the preference coverage A_pref and the final reasoning accuracy do not?"],
        "protocol": {
            "pairs_and_weights": "depth_margin_selection's frozen 558 pairs (dms_pref@v1, data contract APPROVED, "
                                 "its frozen set) at the frozen full-set weights (Σ w = 1), never renormalised, no "
                                 "pair dropped or edited",
            "materialization": "rows.materialize(frozen, formal=True): D's packed calibration rows (seeded shuffle, "
                               "sequential packing with truncation, prefix restart, ordinary causal attention), each "
                               "non-original response an ordinary causal branch, scored on supervised_target_v1 "
                               "(thinking text included), each response normalised by its own scored count; refused "
                               "unless equal, key for key, to the selection's recorded materialization",
            "materialization_reference": {"path": str(mat.relative_to(root)), "sha256": sha256_file(mat),
                                          "summary": json.loads(mat.read_text())},
            "scorer": "mix_driver.MixScorer.measure's loop exactly (R's MarginScorer forwards: "
                      "response_margin.response_logprob_sums per packed row and its branches, head_chunk 1024, "
                      "max_length 8192; float64 weighted terms), with each response's sum also kept per item "
                      "(margin_diag_driver.DiagScorer); J, P, Q and A from the same sums in the same order",
            "load": "mix_driver.load_standalone: Qwen3ForCausalLM.from_pretrained(dtype=bfloat16, sdpa), use_cache "
                    "False, eval, frozen -- the selection's standalone readings. The finals are stored in float32 "
                    "(training's master weights) and cast to bfloat16 on load exactly as the inits were read; every "
                    "loaded tensor is checked equal to its file tensor cast to bfloat16 (the tied head included)",
            "teacher": "not loaded: no part of this measurement needs the teacher's forward (the shared setup still "
                       "downloads its snapshot; nothing reads it)",
            "device": "one NVIDIA L40S, models measured one after another, each freed before the next is fetched"},
        "models": models,
        "gates": {
            "identity": "every fetched file's sha256 the design's; a final's run_completion.json completed_all_steps "
                        "and final_step 9,701; its producing session's closeout COMPLETE; 16 layers and "
                        "2,003,851,776 parameters; the loaded bf16 tensors equal the file's",
            "repeatability": "every model measured twice in the session: J, P, Q, A and every item's two response "
                             "sums equal bit for bit, else STOPPED_NOT_REPRODUCIBLE",
            "reading": "mix.reading_problems: J, P, Q, A finite and |J - (P - Q)| <= decomposition_rel x A "
                       f"({cons['decomposition_rel']!r}, mix_design.json :: consistency)",
            "per_item": "Σ_i (t_i^+ + t_i^-) of the per-item weighted terms equals the reading's J within the same "
                        "bound; every one of the 558 turns has both responses scored",
            "reproduction": "each init's J, P and Q within the registered cross-execution bound "
                            f"({cons['cross_execution_abs']!r}, mix_design.json :: consistency) of its recorded "
                            "selection reading, else STOPPED_CROSS_EXECUTION before any final is fetched",
            "deadline": "before each model, its fetch at the slowest rate this session has seen (20 MB/s before the "
                        "first) plus its load and two readings must end 10 minutes before the billed window's "
                        "deadline, else STOPPED_DEADLINE: the models measured stay secured and a later attempt "
                        "measures only the rest"},
        "consistency": cons,
        "analysis": {
            "per_model": "P, Q, J (the reading and Σ w_i m_i), A_pref weighted, the preferred response's wins "
                         "unweighted (count / 558), m_i > 0 / = 0 / < 0, the per-item margin's quantiles "
                         f"{list(QUANTILES)} and its weighted mean",
            "breakdowns": "pair type (correct_vs_wrong 526; wrong_vs_wrong, unverifiable_vs_wrong, "
                          "unverifiable_vs_unverifiable apart), task domain, subtype, mode (thinking / non-thinking), "
                          "the pair's contrast and the positive's source; each group's share of J",
            "comparisons": "v1.1-mix - R at seed 20260726 (finals) and at init; R seed 20260801 - R seed 20260726; "
                           "each final - its own init: dP, dQ, dJ, dA_pref; preference flips item by item "
                           "(+ to -, - to +); each group's share of dJ; the items whose |w_i dm_i| is largest and dJ "
                           "without them",
            "intervals": f"descriptive: paired percentile 95% cluster bootstrap ({BOOT_DRAWS:,} draws, seed "
                         f"{BOOT_SEED}: the registered analysis' draws and seed) over the 461 source tasks (a task's "
                         "turns and its two modes resampled together); weighted means as ratio estimators; one "
                         "training seed per model, so no interval covers training-seed variation",
            "accuracy": "eval-set-1's recorded static fluid core accuracies, both modes, shown beside J; no "
                        "correlation is computed or claimed from three models"},
        "authorizes": "nothing: a diagnostic; R stays the Stage 1 depth baseline"}


def write_design() -> dict:
    doc = design_doc()
    DESIGN.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return doc


# ---- conditions and completion ------------------------------------------------------------------------------------

def conditions(root: Path) -> dict:
    """What the session's artifact binds by value; the pod re-derives it from its own files: the approved contract,
    its frozen set and the calibration file (`launch.select_conditions`), the design, and every model record the
    design names -- each must still derive the design's sources."""
    from shared import study_engineering as SE
    from stages.depth_margin_selection import launch as L
    d = json.loads((Path(root) / DESIGN.relative_to(REPO)).read_text())
    for m in d["models"]:
        got = source_of(m["key"], m["arm"], m["stage"], Path(root))
        if got != m["source"]:
            raise SE.AuthorizationError(f"{m['key']}: its records no longer derive the design's source")
        if reference_of(m["key"], Path(root)) != m["reference_reading"]:
            raise SE.AuthorizationError(f"{m['key']}: its recorded reading is not the design's")
    return {**L.select_conditions(root), "margin_diag_design_sha256": SE.sha256_file(Path(root) /
                                                                                     DESIGN.relative_to(REPO))}


def records_dir(out: Path) -> Path:
    return Path(out) / "margin_diag" / "records"


def model_problems(rec: dict | None, m: dict, cons: dict, n_items: int = 558) -> list[str]:
    """One model's secured record -> why it is not a valid measurement (empty: valid); every verdict derived again
    from the recorded numbers and the registered bounds."""
    from stages.depth_margin_selection import mix as MX
    if not isinstance(rec, dict):
        return ["absent"]
    bad = []
    if rec.get("key") != m["key"] or rec.get("files_sha256") != m["source"]["files_sha256"]:
        bad.append("not the design's model (key or files)")
    r1, r2 = rec.get("readings") or [None, None]
    for name, r in (("first", r1), ("second", r2)):
        probs = MX.reading_problems(r, cons["decomposition_rel"]) if isinstance(r, dict) else ["absent"]
        bad += [f"{name} reading: {p}" for p in probs]
    if bad:
        return bad
    if any(r1[k] != r2[k] for k in READING_KEYS):
        bad.append("the two readings differ")
    items = rec.get("items") or []
    if len(items) != n_items or len({x["i"] for x in items}) != n_items:
        bad.append(f"{len(items)} items, {n_items} registered")
        return bad
    if any(x.get("repeat_equal") is not True for x in items):
        bad.append("an item's response sums differ between the two readings")
    tot = math.fsum(x["t_pos"] + x["t_neg"] for x in items)
    if abs(tot - r1["J"]) > cons["decomposition_rel"] * r1["A"]:
        bad.append(f"Σ per-item terms {tot!r} is not the reading's J {r1['J']!r}")
    for x in items:
        if not (x["n_pos"] > 0 and x["n_neg"] > 0 and all(math.isfinite(x[k]) for k in ("s_pos", "s_neg"))):
            bad.append(f"item {x['i']}: a response unscored or non-finite")
            break
    ident = rec.get("identity") or {}
    if ident.get("n_layers") != 16 or ident.get("num_parameters") != 2003851776 or \
            ident.get("tensors_equal_file_bf16") is not True:
        bad.append("the loaded model is not the registered 16-layer student")
    if m["stage"] == "final" and not (ident.get("run_completion") or {}).get("completed_all_steps"):
        bad.append("the final's run_completion does not complete every step")
    ref = m.get("reference_reading")
    if ref:
        for k in ("J", "P", "Q"):
            if not abs(float(r1[k]) - float(ref[k])) <= cons["cross_execution_abs"]:
                bad.append(f"{k} {r1[k]!r} is not the recorded {ref[k]!r} within {cons['cross_execution_abs']!r}")
    return bad


def completion_problems(out: Path) -> dict:
    """The secured ``out`` -> {what: why unfinished}; empty = complete."""
    d = design()
    rep = Path(out) / "margin_diag" / "report.json"
    bad = {}
    if not rep.is_file() or json.loads(rep.read_text()).get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    for m in d["models"]:
        p = records_dir(out) / f"{m['key']}.json"
        probs = model_problems(json.loads(p.read_text()) if p.is_file() else None, m, d["consistency"])
        if probs:
            bad[f"model:{m['key']}"] = probs
    return bad


# ---- the analysis ($0, dev box) -----------------------------------------------------------------------------------

def item_meta() -> list[dict]:
    """Per materialized item index: its id, pair type, contrast, mechanism, positive source, category, domain, mode,
    subtype, family and the source task it belongs to (the cluster)."""
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.driver import frozen_path
    from stages.depth_margin_selection.pairs import load as load_pairs
    from stages.depth_margin_selection.pairs import load_items
    items = R.calibration_items(load_items())
    pairs = load_pairs(frozen_path())
    out = []
    for i, it in enumerate(items):
        pr = pairs[it["item_id"]]
        task = it["task_id"] if "task_id" in it else it["source_item"].split("#")[0]
        out.append({"i": i, "item_id": it["item_id"], "pair_type": pr["pair"]["type"],
                    "contrast": pr["negative"].get("contrast"), "mechanism": pr["negative"].get("mechanism"),
                    "positive_source": pr["positive"].get("source"), "category": pr.get("category"),
                    "domain": it["domain"], "mode": it["mode"], "subtype": it["subtype"],
                    "family": it.get("family_id"), "task": str(task).split("|")[0]})
    return out


def _q(xs: list[float], q: float) -> float:
    """Linear-interpolation quantile (numpy's default)."""
    v = sorted(xs)
    pos = q * (len(v) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def per_item(rec: dict) -> dict[int, dict]:
    return {int(x["i"]): x for x in rec["items"]}


def _stats(rows: list[tuple[float, float, float]]) -> dict:
    """(w, s_pos, s_neg) rows -> P, Q, J (weighted means over the rows' weight), A_pref, counts."""
    W = math.fsum(w for w, _a, _b in rows)
    m = [a - b for _w, a, b in rows]
    return {"n": len(rows), "weight": W,
            "P": math.fsum(w * a for w, a, _b in rows) / W, "Q": math.fsum(w * b for w, _a, b in rows) / W,
            "J": math.fsum(w * (a - b) for w, a, b in rows) / W,
            "J_share": math.fsum(w * (a - b) for w, a, b in rows),
            "A_pref": math.fsum(w for (w, _a, _b), x in zip(rows, m) if x > 0) / W,
            "wins": sum(x > 0 for x in m), "ties": sum(x == 0 for x in m), "losses": sum(x < 0 for x in m)}


def model_summary(rec: dict, meta: list[dict], w: dict[int, float]) -> dict:
    it = per_item(rec)
    rows = [(w[i], it[i]["s_pos"], it[i]["s_neg"]) for i in range(len(meta))]
    s = _stats(rows)
    m = [a - b for _w, a, b in rows]
    s.update(reading=rec["readings"][0],
             J_reading_minus_items=float(rec["readings"][0]["J"]) - s["J_share"],
             A_pref_unweighted=s["wins"] / s["n"],
             margin_quantiles={f"q{int(q * 100):02d}": _q(m, q) for q in QUANTILES},
             margin_mean_unweighted=math.fsum(m) / len(m))
    s["by"] = {g: {k: {kk: v for kk, v in _stats([rows[x["i"]] for x in meta if x[g] == k]).items()}
                   for k in sorted({x[g] for x in meta})}
               for g in ("pair_type", "domain", "mode", "subtype", "contrast", "positive_source")}
    s["by"]["pair_class"] = {k: _stats([rows[x["i"]] for x in meta if (x["pair_type"] == "correct_vs_wrong") == (
        k == "correct_vs_wrong")]) for k in ("correct_vs_wrong", "other_strict_preference")}
    return s


def _boot(meta: list[dict], w: dict[int, float], x: dict[int, float]) -> list[float]:
    """Percentile 95% interval of the weighted mean Σ w_i x_i / Σ w_i over resamples of the source tasks: the
    registered analysis' own group bootstrap (`layer_merge_analysis.group_bootstrap`, ratio of the resampled groups'
    sums; numpy default_rng, linear-interpolation percentile) with each task's Σ w_i x_i and Σ w_i."""
    import numpy as np
    from stages.reasoning_inheritance.layer_merge_analysis import group_bootstrap
    tasks = sorted({m["task"] for m in meta})
    k = {t: j for j, t in enumerate(tasks)}
    d, n = np.zeros(len(tasks)), np.zeros(len(tasks))
    for m in meta:
        d[k[m["task"]]] += w[m["i"]] * x[m["i"]]
        n[k[m["task"]]] += w[m["i"]]
    return group_bootstrap(d, n, draws=BOOT_DRAWS, seed=BOOT_SEED)["ci95_percentile"]


def contrast(a: dict, b: dict, meta: list[dict], w: dict[int, float], *, boot: bool = True) -> dict:
    """``a`` minus ``b`` (two models' records), item by item: dP, dQ, dJ, dA_pref (weighted means), each group's
    share of dJ, preference flips and the concentration of dJ."""
    ia, ib = per_item(a), per_item(b)
    n = len(meta)
    sa = {i: (ia[i]["s_pos"], ia[i]["s_neg"]) for i in range(n)}
    sb = {i: (ib[i]["s_pos"], ib[i]["s_neg"]) for i in range(n)}

    allidx = list(range(n))
    x = {"P": {i: sa[i][0] - sb[i][0] for i in allidx}, "Q": {i: sa[i][1] - sb[i][1] for i in allidx},
         "J": {i: (sa[i][0] - sa[i][1]) - (sb[i][0] - sb[i][1]) for i in allidx},
         "A_pref": {i: float(sa[i][0] > sa[i][1]) - float(sb[i][0] > sb[i][1]) for i in allidx}}
    W = math.fsum(w[i] for i in allidx)
    out = {k: {"estimate": math.fsum(w[i] * v[i] for i in allidx) / W} for k, v in x.items()}
    if boot:
        for k in out:
            out[k]["ci95"] = _boot(meta, w, x[k])
    dm = {i: (sa[i][0] - sa[i][1]) - (sb[i][0] - sb[i][1]) for i in allidx}
    c = {i: w[i] * dm[i] for i in allidx}
    sign = lambda x: (x > 0) - (x < 0)                                                      # noqa: E731
    flips = collections.Counter(f"{sign(sb[i][0] - sb[i][1]):+d}->{sign(sa[i][0] - sa[i][1]):+d}" for i in allidx)
    flips_by_type = {}
    for t in ("correct_vs_wrong", "other_strict_preference"):
        sel = [x["i"] for x in meta if (x["pair_type"] == "correct_vs_wrong") == (t == "correct_vs_wrong")]
        flips_by_type[t] = dict(collections.Counter(f"{sign(sb[i][0] - sb[i][1]):+d}->{sign(sa[i][0] - sa[i][1]):+d}"
                                                    for i in sel))
    order = sorted(allidx, key=lambda i: -abs(c[i]))
    dj = math.fsum(c.values())
    tot_abs = math.fsum(abs(v) for v in c.values())
    out["flips"] = {"pos_to_neg": flips.get("+1->-1", 0), "neg_to_pos": flips.get("-1->+1", 0),
                    "all": dict(flips), "by_pair_class": flips_by_type}
    out["by"] = {g: {k: {"dJ_share": math.fsum(c[x["i"]] for x in meta if x[g] == k),
                         "dP_share": math.fsum(w[x["i"]] * (sa[x["i"]][0] - sb[x["i"]][0]) for x in meta if x[g] == k),
                         "dQ_share": math.fsum(w[x["i"]] * (sa[x["i"]][1] - sb[x["i"]][1]) for x in meta if x[g] == k),
                         "n": sum(1 for x in meta if x[g] == k)}
                     for k in sorted({x[g] for x in meta})}
                 for g in ("pair_type", "domain", "mode", "subtype", "contrast", "positive_source")}
    out["concentration"] = {
        "dJ": dj, "sum_abs_contributions": tot_abs,
        "items_with_dJ_sign": sum(1 for v in c.values() if sign(v) == sign(dj)),
        "top_share_of_abs": {str(k): math.fsum(abs(c[i]) for i in order[:k]) / tot_abs for k in (1, 5, 10, 28, 56)},
        "dJ_without_top": {str(k): dj - math.fsum(c[i] for i in order[:k]) for k in (1, 5, 10, 28, 56)},
        "top10": [{"i": i, "item_id": meta[i]["item_id"], "pair_type": meta[i]["pair_type"],
                   "domain": meta[i]["domain"], "mode": meta[i]["mode"], "subtype": meta[i]["subtype"],
                   "contrast": meta[i]["contrast"], "w": w[i], "dm": dm[i], "contribution": c[i],
                   "m_a": sa[i][0] - sa[i][1], "m_b": sb[i][0] - sb[i][1]} for i in order[:10]]}
    return out


def accuracies() -> dict:
    """eval-set-1's recorded static fluid core accuracies (percent), both modes -- shown, never used."""
    two = json.loads((LOGS / "results/comparisons_two_seeds.json").read_text())["modes"]
    mix = json.loads((LOGS / "results/mix_training_comparison.json").read_text())["modes"]
    if two["H-T"]["accuracy_pct"]["R1"] != mix["H-T"]["accuracy_pct"]["R"]:
        raise DMSError("the two comparison records disagree on R seed 20260726")
    return {"R_s20260726": {m: two[m]["accuracy_pct"]["R1"] for m in ("H-T", "H-N")},
            "R_s20260801": {m: two[m]["accuracy_pct"]["R2"] for m in ("H-T", "H-N")},
            "mix_s20260726": {m: mix[m]["accuracy_pct"]["M"] for m in ("H-T", "H-N")},
            "sources": [rel(LOGS / "results/comparisons_two_seeds.json"),
                        rel(LOGS / "results/mix_training_comparison.json")]}


def analyze(evidence: Path) -> dict:
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.driver import frozen_path
    d = design()
    bad = completion_problems(evidence)
    if bad:
        raise DMSError(f"the session's evidence is not COMPLETE: {bad}")
    recs = {m["key"]: json.loads((records_dir(evidence) / f"{m['key']}.json").read_text()) for m in d["models"]}
    meta = item_meta()
    _items, _specs, _coef, w, summary = R.materialize(frozen_path(), formal=True)
    for k, rc in recs.items():
        if [x["item_id"] for x in sorted(rc["items"], key=lambda x: x["i"])] != [x["item_id"] for x in meta]:
            raise DMSError(f"{k}: the record's items are not the materialized order")
    per = {k: model_summary(rc, meta, w) for k, rc in recs.items()}
    pairs = {"mix_minus_R_final_s20260726": ("mix_s20260726", "R_s20260726"),
             "mix_minus_R_init": ("mix_init", "R_init"),
             "R_s20260801_minus_R_s20260726": ("R_s20260801", "R_s20260726"),
             "R_s20260726_minus_R_init": ("R_s20260726", "R_init"),
             "R_s20260801_minus_R_init": ("R_s20260801", "R_init"),
             "mix_s20260726_minus_mix_init": ("mix_s20260726", "mix_init")}
    comps = {name: {"a": a, "b": b, **contrast(recs[a], recs[b], meta, w)} for name, (a, b) in pairs.items()}
    inc_init = per["mix_init"]["J_share"] - per["R_init"]["J_share"]
    inc_final = per["mix_s20260726"]["J_share"] - per["R_s20260726"]["J_share"]
    acc = accuracies()
    table = [{"model": k, "J_init": per["R_init" if k.startswith("R_") else "mix_init"]["reading"]["J"],
              "P": per[k]["reading"]["P"], "Q": per[k]["reading"]["Q"], "J": per[k]["reading"]["J"],
              "A_pref": per[k]["A_pref"], "wins": per[k]["wins"],
              "accuracy_thinking_pct": acc[k]["H-T"], "accuracy_non_thinking_pct": acc[k]["H-N"]}
             for k in ("R_s20260726", "R_s20260801", "mix_s20260726")]
    return {"schema": SCHEMA, "kind": KIND, "role": design()["role"], "design": rel(DESIGN),
            "design_sha256": sha256_file(DESIGN), "evidence": str(evidence), "materialization": summary,
            "models": per, "comparisons": comps,
            "increment": {"init": inc_init, "final": inc_final, "retained_fraction": inc_final / inc_init,
                          "recorded_init_increment": 0.013970620006876822},
            "table": table, "accuracies": acc,
            "limits": ["one training seed per recovered v1.1-mix; R has two -- every interval is over the 461 source "
                       "tasks only and covers no training-seed variation",
                       "A_pref is a preference coverage on 558 fixed teacher-side pairs, never an eval-set-1 accuracy",
                       "three recovered models cannot show whether J and reasoning accuracy are related in general",
                       "the calibration turns are the teacher's own responses; whether training saw them is reported "
                       "apart (results :: training_overlap) and bounds any reading of P"]}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("design", "check", "compare"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--evidence", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "design":
        doc = write_design() if a.write else design_doc()
        print(json.dumps({m["key"]: {k: m["source"][k] for k in ("prefix", "files_sha256")} for m in doc["models"]},
                         indent=1))
        return 0
    if a.cmd == "check":
        from stages.depth_margin_selection import contract as C
        from stages.depth_margin_selection import rows as R
        from stages.depth_margin_selection.driver import frozen_path
        from stages.depth_margin_selection.pairs import load_items
        d = design()
        C.require(load_items(), frozen_path())
        _i, specs, _c, _w, summary = R.materialize(frozen_path(), formal=True)
        want = d["protocol"]["materialization_reference"]["summary"]
        print(json.dumps({"materialization_equal": summary == want, "rows": len(specs),
                          "conditions": conditions(REPO), "design_rederives": design_doc() == d}, indent=1))
        return 0 if summary == want and design_doc() == d else 1
    if not a.evidence:
        raise SystemExit("compare needs --evidence <the secured store/out of the COMPLETE session>")
    res = analyze(Path(a.evidence))
    if a.write:
        RESULT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({"table": res["table"], "increment": res["increment"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
