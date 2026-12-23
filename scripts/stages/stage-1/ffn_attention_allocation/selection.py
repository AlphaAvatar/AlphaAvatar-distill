#!/usr/bin/env python3
"""FAA's selections, as far as they exist before any pod ($0, CPU), and the gates the build checks on the pod.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/selection.py --write | --check

Both arms are built on the ORIGINAL teacher with SOB1's operators (teacher-parent semantics): the FFN selection and
the attention selection each read the unmodified teacher; neither is re-scored on a model the other already pruned.

* **Attention (24 and 8 query heads): selected HERE, from the recorded FULL score table.** The packed search's journal
  holds the ATTENTION state SOB1 reused (``87ee6206...``, ``attention.activation_importance_v1`` on the teacher,
  profile ``calib.hybrid_d4_rh@v2``) with its ``trace.head_scores_per_layer``: every one of the teacher's 32 query
  heads' score ``mean_t ||W_o,h a_h(t)||^2`` in each of the 36 blocks, float64 recorded as exact decimal floats. The
  operator's selection is a pure function of those scores (`select_q_heads_by_score`: per KV group, the top heads by
  score, ties to the lower index), so 24 heads (3 of 4 per group) and 8 heads (1 of 4) follow from the same table.
  Reused only because every identity matches (``identity_checks``): the root teacher, the parent (the unmodified
  teacher, depth 1, one step), the operator id and its signature now, its statistics spec now, the calibration
  profile and the operator config hash TPI1 pins, the packed forward context, the scoring positions (388 items,
  213,361 positions), and the recorded table reproduces the journal's 16-head selection exactly, layer by layer, as
  SOB1's selection record holds it. The 16-head list alone could NOT give 24 or 8 heads (an index-sorted kept list is
  not a ranking); the full table can. On the pod the build re-measures the same table (the operator at 16 heads under
  the journal's config hash, its child equal to the journal state's digest) and stops unless the 24-, 16- and 8-head
  selections from the re-measured table are these.
* **FFN (3,200 and 4,480 neurons): computed ON THE POD.** The journal keeps only the 3,072 kept neurons and SOB1's
  record the 3,840 ones, never the scores; an index-sorted kept list is not a ranking, and TPI1's sealed statistics
  file holds FFN sums under ANOTHER profile (``calib.hybrid_d4_rh@v2``, the width operator's), not the FFN's
  (``calib.hybrid_d4_base@v2``). So the FFN operator runs on the teacher once (one statistics pass, ~3.5 min on an
  L40S) at 3,072 (must equal the journal's FFN state, bit for bit), 3,840 (must equal SOB1's FFN child), 3,200 and
  4,480, all under the journal's config hash; the pass's per-neuron scores are kept as evidence for later reuse.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.ffn_attention_allocation.selection/v1"
ATTENTION_STATE = "87ee62059aa27519ff4643dec02300f4"
TPI1_SELECTION = "configs/stages/stage-1/teacher_parent_initialization/selection.json"
SOB1_BUILD = "logs/stages/stage-1/single_operator_budget/runs/{run}/evidence/ffn_attention/records/build.json"


def journal_path(root: Path = REPO) -> tuple[Path, str]:
    src = C.read_json(Path(root) / C.central(root)["selection"])["source"]["journal"]
    return Path(root) / src["path"], src["sha256"]


def journal_state(state_id: str, root: Path = REPO) -> dict:
    p, sha = journal_path(root)
    if not p.is_file():
        raise C.FAAError(f"{C.rel(p)} is not on this machine: the recorded score table cannot be read")
    if C.sha256_file(p) != sha:
        raise C.FAAError(f"{C.rel(p)} is not the journal SOB1's selection pins ({sha[:12]})")
    with open(p) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("state_id") == state_id:
                return r
    raise C.FAAError(f"state {state_id} is not in the journal")


def identity_checks(row: dict, root: Path = REPO) -> dict:
    """Each condition for reusing the recorded scores on the teacher, with what the journal says and what holds now."""
    from aadistill.initialization.operators.attention.gqa.activation_importance import (
        ATTENTION_ACTIVATION_IMPORTANCE_V1, ATTENTION_STATS_SPEC)
    cd = C.central_design(root)
    tsel = C.read_json(Path(root) / TPI1_SELECTION)["steps"]["ATTENTION"]
    sel = C.read_json(Path(root) / C.central(root)["selection"])
    op = cd["operators"]["ATTENTION"]
    step = row["steps"][0] if len(row.get("steps") or []) == 1 else {}
    tr = step.get("trace") or {}
    sp = tr.get("scoring_positions") or {}
    prof = cd["calibration"]["before_packing"][op["profile_id"]]
    checks = {
        "the root teacher is the design's": {
            "journal": [row.get("root_teacher_id"), row.get("root_teacher_sha256")],
            "ok": (row.get("root_teacher_id"), row.get("root_teacher_sha256"))
            == (cd["teacher"]["root_teacher_id"], cd["teacher"]["root_teacher_sha256"])},
        "the parent is the unmodified teacher (depth 1, one step)": {
            "parent_id": row.get("parent_id"), "root_state_id": sel["source"]["root_state_id"],
            "depth": row.get("depth"), "steps": len(row.get("steps") or []),
            "reference": (step.get("local_metrics") or {}).get("reference"),
            "ok": row.get("parent_id") == sel["source"]["root_state_id"] and row.get("depth") == 1
            and len(row.get("steps") or []) == 1 and (step.get("local_metrics") or {}).get("reference") == "parent_state"},
        "the operator and its signature now": {
            "impl_id": step.get("impl_id"), "impl_signature_hash": step.get("impl_signature_hash"),
            "signature_now": ATTENTION_ACTIVATION_IMPORTANCE_V1.signature_hash,
            "ok": step.get("impl_id") == op["impl_id"] == tsel["impl_id"]
            and step.get("impl_signature_hash") == ATTENTION_ACTIVATION_IMPORTANCE_V1.signature_hash
            == tsel["impl_signature_hash"]},
        "the statistics spec now": {
            "journal": tr.get("stats_spec"), "now": ATTENTION_STATS_SPEC.spec_hash,
            "ok": tr.get("stats_spec") == ATTENTION_STATS_SPEC.spec_hash},
        "the calibration profile and the operator config TPI1 pins": {
            "profile_id": step.get("profile_id"), "profile_hash": step.get("profile_hash"),
            "config_hash": step.get("config_hash"), "tpi1": {k: tsel[k] for k in ("profile_id", "profile_hash",
                                                                                   "config_hash")},
            "ok": (step.get("profile_id"), step.get("profile_hash"), step.get("config_hash"))
            == (tsel["profile_id"], tsel["profile_hash"], tsel["config_hash"]) and step.get("profile_id") == op["profile_id"]},
        "the packed forward context": {
            "journal": tr.get("forward_context"), "design": cd["calibration"]["forward_context"],
            "ok": tr.get("forward_context") == cd["calibration"]["forward_context"]},
        "the scoring positions": {
            "position_policy": sp.get("position_policy"), "n_items": sp.get("n_items"),
            "active": (sp.get("token_axis") or {}).get("active"), "admitted_positions": tr.get("admitted_positions"),
            "design": {"items": prof["items"], "unique_scored_positions": prof["unique_scored_positions"]},
            "ok": sp.get("n_items") == prof["items"] and (sp.get("token_axis") or {}).get("active")
            == prof["unique_scored_positions"] == tr.get("admitted_positions")},
        "the execution (micro-batch, batch packing)": {
            "micro_batch_size": tr.get("micro_batch_size"), "calibration_batch_packing": tr.get("calibration_batch_packing"),
            "ok": (tr.get("micro_batch_size"), tr.get("calibration_batch_packing")) == (1, "original_order_v1")},
    }
    return checks


def score_table(row: dict) -> list[list[float]]:
    tr = row["steps"][0]["trace"]
    t = tr["head_scores_per_layer"]
    nq = int(tr["q_heads"][0])
    if len(t) != 36 or any(len(x) != nq for x in t) or not all(math.isfinite(float(s)) and float(s) >= 0
                                                                 for x in t for s in x):
        raise C.FAAError("the recorded score table is not 36 x the teacher's query heads of finite non-negative scores")
    return [[float(s) for s in x] for x in t]


def select(scores: list[list[float]], n_q: int, n_kv: int, keep: int) -> dict:
    from aadistill.initialization.operators.attention.gqa._common import select_q_heads_by_score, selection_margins
    kept = [select_q_heads_by_score(s, n_q, n_kv, keep) for s in scores]
    margins = [selection_margins(s, n_q, n_kv, keep) for s in scores]
    share = [sum(s[h] for h in k) / sum(s) for s, k in zip(scores, kept)]
    flat = [m for row in margins for m in row]
    return {"num_attention_heads": keep, "per_kv_group": keep // n_kv,
            "query_heads": {str(b): k for b, k in enumerate(kept)},
            "selection_margin_per_layer": margins,
            "smallest_margin": min(flat), "smallest_margin_at": [[b, g] for b, row in enumerate(margins)
                                                                 for g, m in enumerate(row) if m == min(flat)],
            "retained_write_energy_share": {"per_layer": [round(x, 6) for x in share],
                                            "mean": round(sum(share) / len(share), 6), "min": round(min(share), 6)}}


def attention(root: Path = REPO) -> dict:
    row = journal_state(ATTENTION_STATE, root)
    checks = identity_checks(row, root)
    scores = score_table(row)
    tr = row["steps"][0]["trace"]
    n_q, n_kv = int(tr["q_heads"][0]), int(tr["kv_heads"])
    sob1 = C.read_json(Path(root) / C.central(root)["selection"])["ffn_attention"]["attention"]
    q16 = select(scores, n_q, n_kv, int(sob1["num_attention_heads"]))
    journal_q16 = [list(x) for x in tr["kept_q_heads_per_layer"]]
    rep = {"from_the_table": [q16["query_heads"][str(b)] for b in range(36)],
           "equals_the_journal_trace": [q16["query_heads"][str(b)] for b in range(36)] == journal_q16,
           "equals_the_journal_artifact": [q16["query_heads"][str(b)] for b in range(36)]
           == [list(x) for x in row["steps"][0]["artifacts"]["kept_heads"]],
           "equals_sob1_selection": q16["query_heads"] == {k: list(v) for k, v in sob1["query_heads"].items()}}
    checks["the recorded table reproduces the journal's and SOB1's 16-head selection"] = {
        **{k: v for k, v in rep.items() if k != "from_the_table"},
        "ok": rep["equals_the_journal_trace"] and rep["equals_the_journal_artifact"] and rep["equals_sob1_selection"]}
    bad = [k for k, v in checks.items() if not v["ok"]]
    if bad:
        raise C.FAAError(f"the recorded attention scores may not be reused: {bad}")
    per_arm = {}
    for arm, a in C.arms(root).items():
        q = int(a["geometry"]["num_attention_heads"])
        per_arm[arm] = select(scores, n_q, n_kv, q)
        nest = all(set(per_arm[arm]["query_heads"][str(b)]) >= set(q16["query_heads"][str(b)]) if q > 16 else
                   set(per_arm[arm]["query_heads"][str(b)]) <= set(q16["query_heads"][str(b)]) for b in range(36))
        per_arm[arm]["nested_with_the_16_head_selection"] = nest
    return {"source": {"journal": {"path": C.rel(journal_path(root)[0]), "sha256": journal_path(root)[1]},
                       "state_id": ATTENTION_STATE, "artifact_digest": row["artifact_digest"],
                       "impl_id": row["steps"][0]["impl_id"], "profile_id": row["steps"][0]["profile_id"],
                       "config_hash": row["steps"][0]["config_hash"], "score": tr["score"],
                       "teacher_query_heads": n_q, "kv_heads": n_kv},
            "identity_checks": checks, "all_ok": True,
            "q16_gate": {"num_attention_heads": 16, "artifact_digest": sob1["artifact_digest"],
                         "smallest_margin": q16["smallest_margin"],
                         "rule": "on the pod: the 16-head child of the teacher must equal the journal state's digest, "
                                 "and the re-measured table's 24-, 16- and 8-head selections must equal these"},
            "arms": per_arm}


def ffn(root: Path = REPO) -> dict:
    sel = C.read_json(Path(root) / C.central(root)["selection"])["ffn_attention"]["ffn"]
    tsel = C.read_json(Path(root) / TPI1_SELECTION)["steps"]["FFN"]
    from aadistill.initialization.operators.ffn.dense.activation_importance import FFN_ACTIVATION_IMPORTANCE_V0
    b = C.read_json(Path(root) / SOB1_BUILD.format(run=C.central(root)["init_run"]))
    if (sel["impl_id"], sel["profile_id"], sel["config_hash"]) != (tsel["impl_id"], tsel["profile_id"],
                                                                   tsel["config_hash"]):
        raise C.FAAError("SOB1's FFN step is not TPI1's pinned one")
    if FFN_ACTIVATION_IMPORTANCE_V0.signature_hash != tsel["impl_signature_hash"]:
        raise C.FAAError("the FFN operator's signature moved since the journal")
    if not (b["gates"]["FFN@3072"]["equal"] and b["ffn"]["intermediate_size"] == 3840):
        raise C.FAAError("SOB1's build record does not hold its passed FFN gate and its 3,840 child")
    return {"impl_id": sel["impl_id"], "profile_id": sel["profile_id"], "config_hash": sel["config_hash"],
            "impl_signature_hash": tsel["impl_signature_hash"],
            "gates": {"3072": {"artifact_digest": sel["gate"]["artifact_digest"], "state_id": sel["gate"]["state_id"],
                               "source": "the journal's FFN state on the teacher (SOB1 selection.json :: ffn_attention.ffn.gate)"},
                      "3840": {"artifact_digest": b["ffn"]["child_artifact_digest"],
                               "source": f"SOB1's FFN child at 3,840 ({C.rel(Path(root) / SOB1_BUILD.format(run=C.central(root)['init_run']))} :: ffn.child_artifact_digest)"}},
            "targets": {arm: int(a["geometry"]["intermediate_size"]) for arm, a in C.arms(root).items()},
            "statistics_pass": "one pass shared by all four sizes (StatsCache), on the teacher, under the journal's "
                               "config hash; its per-neuron scores E[|a_j|] x ||down column j|| (36 x 9,728) are kept "
                               "as evidence (records/ffn_scores.safetensors)",
            "why_on_the_pod": "no full FFN score table exists: the journal holds only the 3,072 kept neurons and SOB1 "
                              "the 3,840 ones (index-sorted lists, not rankings); TPI1's sealed statistics hold FFN sums "
                              "under calib.hybrid_d4_rh@v2, not the FFN profile calib.hybrid_d4_base@v2"}


def build_doc(root: Path = REPO) -> dict:
    src = C.read_json(Path(root) / C.central(root)["selection"])
    return {"schema": SCHEMA, "round_sha256": C.sha256_file(Path(root) / C.rel(C.ROUND)),
            "n_root_blocks": int(src["n_root_blocks"]),
            "source": src["source"],
            "central_selection": {"path": C.central(root)["selection"],
                                  "sha256": C.sha256_file(Path(root) / C.central(root)["selection"])},
            "rule": "every selection on the original teacher (teacher-parent semantics); the attention here, the FFN on "
                    "the pod (module docstring)",
            "attention": attention(root), "ffn": ffn(root), "authorizes": "nothing"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    doc = C.dumps(build_doc())
    if a.check:
        same = C.SELECTION.is_file() and C.SELECTION.read_text() == doc
        print("selection.json is the derivation" if same else "REFUSED: selection.json is not the derivation")
        return 0 if same else 1
    C.SELECTION.parent.mkdir(parents=True, exist_ok=True)
    C.SELECTION.write_text(doc)
    print(f"wrote {C.rel(C.SELECTION)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
