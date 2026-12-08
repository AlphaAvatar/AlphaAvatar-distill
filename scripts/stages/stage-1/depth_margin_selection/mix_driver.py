#!/usr/bin/env python3
"""On-pod driver of v1.1-mix's selection (session kind ``dms_mix_select``, arm ``depth_margin_mix``).

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1 \\
        /opt/train/bin/python scripts/stages/stage-1/depth_margin_selection/mix_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda [--resume <secured evidence or archive>]

    # $0 on the dev box: the design's pins, the segments, the data contract, the materialization (nothing loaded)
    ... mix_driver.py --check-only --out <s>/out --work <s>/w --status <s>/st

What runs (``configs/stages/stage-1/depth_margin_selection/mix_design.json``):

1. the data contract (`contract.require`) before the teacher loads; the teacher checked by its bytes (`teacher.load`);
2. the base gate: R's init fetched from the relay and re-hashed (a16c81ad...), each of its tensors equal to the
   teacher's at R's mapping;
3. the scorer: the frozen pairs materialized (`rows.materialize(formal=True)`), `MixScorer` on the teacher (R's
   `MarginScorer` plus each forward's preferred / dispreferred split);
4. the J gates, BEFORE any candidate exists: J(R) by bypass twice (bit for bit equal, else STOP); then the
   cross-execution gate: the standalone R init's J and depth_margin_selection's recorded J of R each within the
   registered bound of the bypass J (`mix_design.json :: consistency`), else STOP before the statistics;
5. the statistics for R's 10 groups (19 pairs) and the alignments, persisted as they are made (a takeover reuses
   them under their recorded hashes);
6. every candidate block (Alpha: M-act; Delta: unit coefficients) from the teacher's ORIGINAL blocks, before any
   block is overwritten;
7. the selection, segment by segment: J_Keep re-measured (equal to the previous choice, else STOP), J_Alpha and
   J_Delta with the candidate written into its slot, the rule (`mix.decide`), ``records/steps/<k>.json`` written
   the moment it is decided. EVERY formal reading (the gates', each candidate's, the final's) must be valid
   (`mix.reading_problems`: J, P, Q finite, |J - (P - Q)| within its float64 bound), else STOP before it is used;
8. the final: the student rebuilt from its slots (`frozen_mapping.keep_blocks`), saved, loaded again from those
   bytes and J measured on the standalone model; its J within the registered bound of the last accepted candidate's
   and of J(R) + the chosen increments, else REFUSED (nothing uploaded, not COMPLETE); R itself when every segment
   keeps Keep, else the new init put on the relay with its record; ``depth_margin_mix/selection_record.json``.

A science stop (STOPPED_* / REFUSED_*) writes its evidence (``records/stop.json``) and the selection record and exits
1: a deterministic reading, never retried unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection import mix as M  # noqa: E402
from stages.depth_margin_selection import search as S  # noqa: E402
from stages.depth_margin_selection.common import sha256_file  # noqa: E402
from stages.depth_margin_selection.driver import Status, frozen_path, utc, write_json  # noqa: E402

SCHEMA = "aadistill.stage1.depth_margin_mix.selection_record/v1"
#: depth_margin_selection's recorded J of R (journal_real.json, round 19's chosen J_after)
DMS_J_OF_R = 0.09427410996121227
STATS = "merge_statistics"


class MixScorer(S.MarginScorer):
    """R's scorer; `measure` adds, from the SAME per-row forwards, the weighted preferred-response score P and the
    weighted dispreferred-response score Q (J = P - Q). Its J sums each row's terms exactly as `objective` does."""

    def measure(self, skip=frozenset()) -> dict:
        import torch
        from aadistill.initialization.statistics.contribution import bypassed_blocks
        from aadistill.initialization.statistics.response_margin import response_logprob_sums
        t0 = time.time()
        j = p = q = a = 0.0
        with torch.no_grad(), bypassed_blocks(self.model, set(skip)):
            for sp, c in self.rows:
                ids = torch.tensor([sp.ids], dtype=torch.long, device=self.device)
                s = response_logprob_sums(self.adapter, self.model, ids, sp.branches, sp.responses, chunk=self.chunk,
                                          max_length=self.max_length, device=self.device)
                cc = torch.tensor(c, dtype=torch.float64, device=s.sums.device)
                terms = cc * s.sums.to(torch.float64)
                j += float(terms.sum())
                p += float(terms[cc > 0].sum())
                q -= float(terms[cc < 0].sum())
                a += float(terms.abs().sum())
        return {"J": j, "P": p, "Q": q, "A": a, "seconds": round(time.time() - t0, 1)}


def records(out: Path) -> Path:
    return Path(out) / M.ARM / "records"


class Stop(M.MixError):
    """A science stop: the session records it and ends; nothing is decided or uploaded on what stopped it."""

    def __init__(self, status: str, why: str, evidence: dict | None = None):
        super().__init__(why)
        self.status, self.why, self.evidence = status, why, evidence or {}


def checked(r: dict, where: str, rel: float) -> dict:
    """A formal reading, refused (STOPPED_INVALID_READING) unless finite and J = P - Q within its bound."""
    bad = M.reading_problems(r, rel)
    if bad:
        raise Stop("STOPPED_INVALID_READING", f"{where}: {bad}", {"where": where, "reading": r, "problems": bad})
    return r


def r_gate(bypass: float, standalone: float, recorded: float, tol: float) -> list[dict]:
    """The cross-execution comparisons of J(R), before any candidate exists."""
    return [M.agreement("J(R): standalone R init (relay) vs bypass on the teacher", standalone, bypass, tol),
            M.agreement("J(R): bypass vs depth_margin_selection's recorded J of R", bypass, recorded, tol)]


def final_gate(j_r: float, inc: dict, final_j: float, tol: float) -> list[dict]:
    """The cross-execution comparisons of the selected student: its standalone J (saved, reloaded) against the last
    accepted candidate's bypass J and against J(R) + the chosen increments."""
    return [M.agreement("J(v1.1-mix): standalone (saved, reloaded) vs the last accepted candidate's bypass J",
                        final_j, inc["last_chosen_J"], tol),
            M.agreement("J(v1.1-mix): standalone vs J(R) + the sum of the chosen increments", final_j,
                        float(j_r) + float(inc["sum"]), tol)]


# ---- the base --------------------------------------------------------------------------------------------------------

def fetch_r_init(ini: dict, work: Path) -> Path:
    """R's init from its relay copy (the init record's), every file re-hashed, under ``work/r_init``."""
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    rec = json.loads((REPO / ini["init_record"]["path"]).read_text())["relay"]["init"]
    dest = Path(work) / "r_init"
    w = dest / "model.safetensors"
    if not (w.is_file() and sha256_file(w) == ini["model_safetensors_sha256"]):
        sub = {k: v for k, v in rec["files_sha256"].items() if k.startswith("init/")}
        flat = {**rec, "files_sha256": {k.removeprefix("init/"): v for k, v in sub.items()},
                "prefix": f"{rec['prefix']}/init"}
        nbytes = sum(v for k, v in (rec.get("bytes") or {}).items() if k.startswith("init/"))
        got = R.run_online("get", {"record": flat, "dest": str(dest)},
                           timeout_s=max(3600.0, TD.transfer_seconds(nbytes, TD.durability(), up=False) + 600))
        if not got.get("verified"):
            raise M.MixError(f"R's init did not restore from the relay: {str(got)[:400]}")
    if sha256_file(w) != ini["model_safetensors_sha256"]:
        raise M.MixError("R's init on the pod is not a16c81ad...")
    return dest


def base_gate(adapter, teacher, r_dir: Path, kept: list[int], seed: int) -> dict:
    """Every tensor of R's init equal to the teacher's at R's mapping (`keep_blocks` over R's kept blocks), under the
    names R's file holds: `inits.build` saves the INNER model (``getattr(child, "model", child)``), so its keys carry
    no ``model.`` prefix and no ``lm_head`` (the head is tied to the embedding, checked here)."""
    import torch
    from safetensors.torch import load_file
    from aadistill.initialization.planning.frozen_mapping import keep_blocks
    got = load_file(str(r_dir / "model.safetensors"))
    child = keep_blocks(adapter, teacher, kept, seed=seed)
    tied = bool(getattr(child.config, "tie_word_embeddings", False))
    want = {k: v.detach().cpu() for k, v in getattr(child, "model", child).state_dict().items()}
    names = sorted(want)
    diff = [n for n in names if n not in got or not torch.equal(got[n], want[n])]
    extra = sorted(set(got) - set(names))
    del child
    if not tied:
        raise M.MixError("the teacher's head is not tied: R's file (the inner model) would not hold it")
    if diff or extra:
        raise M.MixError(f"R's init is not the teacher at R's mapping: {diff[:6]} / extra {extra[:6]}")
    return {"tensors": len(names), "equal_to_teacher_at_mapping": len(names), "tied_head": tied,
            "names": "the inner model's (inits.build saves getattr(child, 'model', child))",
            "sha256": sha256_file(r_dir / "model.safetensors")}


def load_standalone(adapter, path: Path, device: str):
    import torch
    from transformers import Qwen3ForCausalLM
    m = Qwen3ForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, attn_implementation="sdpa")
    m.config.use_cache = False
    m = m.to(device).eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


# ---- the statistics and the candidates -------------------------------------------------------------------------------

def statistics(adapter, teacher, segs, work: Path, out: Path, device: str, status: Status, run_id: str) -> dict:
    """M-act's inputs for R's groups: the statistics pass and the 19 alignments (V1's calls, THESE groups), saved;
    reused from an earlier attempt only when its file hashes as recorded."""
    import torch
    from safetensors.torch import load_file, save_file
    from stages.depth_merge import merge as DM
    from stages.reasoning_inheritance import layer_merge as LMX
    from stages.teacher_parent_initialization import init_driver as TI
    rec_p = records(out) / "statistics.json"
    ten_p = records(out) / f"{STATS}.safetensors"
    if rec_p.is_file() and ten_p.is_file():
        rec = json.loads(rec_p.read_text())
        if rec.get("tensors_sha256") == sha256_file(ten_p):
            status.mark("STATISTICS_REUSED")
            return {"stats": load_file(str(ten_p)), "record": {**rec, "reused": True}}
    dmr1 = json.loads((REPO / "configs/stages/stage-1/depth_merge/design.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = False                 #: PearsonMoments refuses TF32
    torch.set_float32_matmul_precision("highest")
    s = TI.session(Path(work) / "session", device)
    _items, active, batches = DM.calibration(s, teacher, device, dmr1)
    t0 = time.time()
    spans = [s_["group"] for s_ in segs]
    st = LMX.collect_statistics(adapter, teacher, spans, batches, active)
    exp = dmr1["statistics"]["expected"]
    rec = {"sequences": st.sequences, "positions": st.positions, "seconds": round(time.time() - t0, 1),
           "groups": [list(x) for x in spans], "protocol": "configs/stages/stage-1/depth_merge/design.json :: statistics"}
    if (st.sequences, st.positions) != (exp["packed_sequences"], exp["statistics_positions"]):
        raise M.MixError(f"{st.sequences} sequences / {st.positions} positions; the design expects "
                         f"{exp['packed_sequences']} / {exp['statistics_positions']}")
    write_json(rec_p.with_name("statistics_pass.json"), rec)
    status.mark("STATISTICS_COLLECTED")
    al_dir = records(out) / "alignments"
    persisted = {p.stem.replace("-", "->"): json.loads(p.read_text()) for p in sorted(al_dir.glob("*.json"))} \
        if al_dir.is_dir() else {}

    def on_pair(tag: str, x: dict) -> None:
        write_json(al_dir / f"{tag.replace('->', '-')}.json", {**x, "run_id": run_id, "utc": utc()})
        status.mark(f"PAIR_ALIGNED:{tag}")
    n_q, n_kv, _hd = adapter.head_groups(adapter.spec_of(teacher))
    t1 = time.time()
    al, rec["alignment_reuse"] = DM.pair_alignments(st, n_q, n_kv, persisted=persisted, on_pair=on_pair)
    rec["alignment_seconds"] = round(time.time() - t1, 1)
    rec["pairs"] = sorted(f"{a}->{b}" for a, b in al)
    stats = LMX.statistics_tensors(st, al)
    del st
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tmp = ten_p.with_name(f".{ten_p.name}.partial")
    ten_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(stats, str(tmp))
    os.replace(tmp, ten_p)
    rec.update(tensors_sha256=sha256_file(ten_p), saved_utc=utc())
    write_json(rec_p, rec)
    status.mark("STATISTICS_SAVED")
    return {"stats": stats, "record": rec}


def candidates(adapter, teacher, segs, stats) -> tuple[dict, dict, dict]:
    """(originals, candidate tensors, records): each segment's slot's ORIGINAL teacher tensors, its Alpha and Delta
    blocks cast once to the slot's dtype, all on the host, computed before any block is overwritten."""
    import torch
    from aadistill.initialization.planning import layer_merge as LM
    from stages.reasoning_inheritance import layer_merge as LMX
    blocks = adapter.blocks(teacher)
    orig, cand, rec = {}, {}, {}
    for s in segs:
        dtype = next(blocks[s["slot"]].parameters()).dtype
        #: bf16 holds the teacher's values exactly (they are bf16); restoring writes them back bit for bit
        orig[s["slot"]] = {k: v.detach().cpu().to(dtype) for k, v in LM.block_tensors(adapter, blocks[s["slot"]]).items()}
        alpha, how = LMX.merged_tensors(adapter, teacher, s["group"], "M-act", stats)
        group = [{k: v.detach().cpu() for k, v in LM.block_tensors(adapter, blocks[b]).items()} for b in s["group"]]
        delta = M.delta_tensors(group)
        cand[s["k"]] = {"Alpha": {k: v.to(dtype) for k, v in alpha.items()},
                        "Delta": {k: v.to(dtype) for k, v in delta.items()}}
        r = {"Alpha": {"method": "M-act", "anchor": s["anchor"], "group": list(s["group"]), **how,
                       "digests": M.tensor_digests(cand[s["k"]]["Alpha"])},
             "Delta": {"formula": f"theta_{s['anchor']} + sum over {list(s['group'][1:])} of (theta_i - "
                                  f"theta_{s['anchor']})", "digests": M.tensor_digests(cand[s["k"]]["Delta"])},
             "Keep": {"what": ("the kept block as the teacher has it" if s["kind"] == "absorbed"
                               else "the run skipped; no layer added"), "digests": M.tensor_digests(orig[s["slot"]])
                      if s["kind"] == "absorbed" else None}}
        if s["kind"] == "absorbed" and len(s["group"]) == 2:
            b = group[1]
            same = all(torch.equal(cand[s["k"]]["Delta"][k], b[k].to(dtype)) for k in b)
            r["Delta"]["single_removed_block"] = {
                "equals_teacher_block_bit_for_bit": same,
                "weight_source": f"teacher block {s['group'][1]} (0-based; {s['group'][1] + 1} 1-based), original "
                                 "weights" if same else "theta_b up to rounding"}
        rec[s["k"]] = r
    return orig, cand, rec


def write_slot(adapter, teacher, slot: int, tensors: dict) -> None:
    import torch
    from aadistill.initialization.planning import layer_merge as LM
    with torch.no_grad():
        LM.write_block(adapter, adapter.blocks(teacher)[slot], tensors)


def student_identity(adapter, teacher, segs, choices, kept) -> str:
    """The student's identity: the sha256 of its slots' per-tensor digests, in student order."""
    from aadistill.initialization.planning import layer_merge as LM
    blocks = adapter.blocks(teacher)
    return M.canonical_sha256([[slot, M.tensor_digests({k: v.detach().cpu() for k, v in
                                                        LM.block_tensors(adapter, blocks[slot]).items()})]
                               for slot in M.slots(segs, choices, kept)])


# ---- the run ---------------------------------------------------------------------------------------------------------

def select(scorer: MixScorer, adapter, teacher, segs, kept, cand, orig, out: Path, status: Status, tol: float,
           restored: dict[int, dict], j_r: float, rel: float | None = None) -> tuple[dict, list[dict]]:
    """Step 7 of the module docstring. ``restored``: segment -> its recorded step (applied, never re-scored).
    ``rel``: the registered decomposition bound (None: the design's)."""
    rel = M.consistency()["decomposition_rel"] if rel is None else float(rel)
    choices: dict[int, str] = {}
    steps: list[dict] = []
    prev = None
    for s in segs:
        k = s["k"]
        if k in restored:
            st = restored[k]
            choices[k] = st["choice"]
            if st["choice"] != "Keep":
                write_slot(adapter, teacher, s["slot"], cand[k][st["choice"]])
            if student_identity(adapter, teacher, segs, choices, kept) != st["accepted_identity"]:
                raise M.MixError(f"segment {k}: the restored student is not the recorded one")
            steps.append(st)
            status.mark(f"SEGMENT_RESTORED_{k}")
            continue
        meas = {"Keep": checked(scorer.measure(M.skip_set(segs, choices, kept)), f"segment {k} Keep", rel)}
        ref = prev if prev is not None else (j_r if not steps else None)
        if ref is not None and meas["Keep"]["J"] != ref:
            raise Stop("STOPPED_NOT_REPRODUCIBLE", f"segment {k}: J_Keep {meas['Keep']['J']!r} is not the previous "
                       f"choice's {ref!r}; STOP (not reproducible)", {"segment": k, "J_Keep": meas["Keep"], "ref": ref})
        for c in ("Alpha", "Delta"):
            write_slot(adapter, teacher, s["slot"], cand[k][c])
            meas[c] = scorer.measure(M.skip_set(segs, {**choices, k: c}, kept))
            write_slot(adapter, teacher, s["slot"], orig[s["slot"]])
            checked(meas[c], f"segment {k} {c}", rel)
        j = {c: meas[c]["J"] for c in M.CANDIDATES}
        choice = M.decide(j, tol)
        choices[k] = choice
        if choice != "Keep":
            write_slot(adapter, teacher, s["slot"], cand[k][choice])
        st = {"segment": k, "kind": s["kind"], "group": list(s["group"]), "kept_before_1_based": s["kept_before"] + 1,
              "removed_1_based": s["removed_1_based"], "J": j, "P": {c: meas[c]["P"] for c in M.CANDIDATES},
              "Q": {c: meas[c]["Q"] for c in M.CANDIDATES}, "A": {c: meas[c]["A"] for c in M.CANDIDATES},
              "seconds": {c: meas[c]["seconds"] for c in M.CANDIDATES},
              "alpha_minus_keep": j["Alpha"] - j["Keep"], "delta_minus_keep": j["Delta"] - j["Keep"],
              "choice": choice, "tolerance": tol,
              "chosen_change": ({"dJ": j[choice] - j["Keep"], "dP": meas[choice]["P"] - meas["Keep"]["P"],
                                 "dQ": meas[choice]["Q"] - meas["Keep"]["Q"]} if choice != "Keep" else None),
              "layers_after": len(M.slots(segs, choices, kept)),
              "accepted_identity": student_identity(adapter, teacher, segs, choices, kept), "utc": utc()}
        write_json(records(out) / "steps" / f"{k}.json", st)
        status.mark(f"SEGMENT_DECIDED_{k}_{choice}")
        steps.append(st)
        prev = j[choice]
    return choices, steps


def restore(src: Path, out: Path) -> list[str]:
    """An earlier attempt's secured records (statistics, alignments, steps) into ``out`` (never over a file)."""
    src = Path(src)
    if src.is_file():
        tmp = Path(out).parent / "resume_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(tmp, filter="data")
        src = tmp
    got = []
    for p in sorted(src.rglob(f"{M.ARM}/records/**/*")):
        if not p.is_file():
            continue
        rel = p.relative_to(next(x for x in p.parents if x.name == M.ARM))
        dest = Path(out) / M.ARM / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            got.append(str(rel))
    return got


def run(out: Path, work: Path, device: str, status: Status, run_id: str) -> dict:
    d = M.design()
    tol = M.tolerance(d)                                         #: registered before any candidate is read
    cons = M.consistency(d)                                      #: registered before any formal measurement
    ini = M.base()
    kept = list(ini["kept_layers"])
    segs = M.segments(kept)
    bad = M.segment_problems(segs, d)
    if bad:
        raise M.MixError(f"the segments are not the registered ones: {bad}")
    rec = {"schema": SCHEMA, "run_id": run_id, "arm": M.ARM, "started_utc": utc(),
           "design_sha256": sha256_file(M.DESIGN), "segments": segs, "tolerance": tol, "consistency": cons}
    try:
        return _run(rec, d, ini, kept, segs, tol, cons, out, work, device, status, run_id)
    except Stop as e:
        return stopped(rec, e, out, status)


def stopped(rec: dict, e: Stop, out: Path, status: Status) -> dict:
    """A science stop's evidence and the selection record (never COMPLETE)."""
    rec.update(status=e.status, stop={"why": e.why, "evidence": e.evidence, "utc": utc()}, finished_utc=utc())
    write_json(records(out) / "stop.json", rec["stop"])
    write_json(Path(out) / M.ARM / "selection_record.json", rec)
    status.mark(f"STOP_{e.status}")
    return rec


def _run(rec, d, ini, kept, segs, tol, cons, out, work, device, status, run_id) -> dict:
    import torch
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.planning.frozen_mapping import keep_blocks
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection import teacher as T
    from stages.depth_margin_selection.common import design as dms_design
    from stages.depth_margin_selection.pairs import load_items
    dms = dms_design()
    rel, xtol = cons["decomposition_rel"], cons["cross_execution_abs"]
    seed = int(dms["selection"]["init_seed"])
    fz = frozen_path(dms)
    C.require(load_items(), fz)                                  #: 1. before the teacher loads
    register_builtin_adapters()
    adapter = get_adapter("qwen3")
    teacher, trec = T.load(device)
    rec["teacher"] = {k: trec[k] for k in ("root_teacher_id", "root_teacher_sha256")}
    status.mark("TEACHER_LOADED")
    r_dir = fetch_r_init(ini, work)                              #: 2.
    rec["gates"] = {"base": base_gate(adapter, teacher, r_dir, kept, seed)}
    status.mark("BASE_CHECKED")
    _items, specs, coef, _w, summary = R.materialize(fz, formal=True)   #: 3.
    write_json(records(out) / "materialization.json", summary)
    sel = dms["selection"]
    ctx = int(dms["calibration"]["forward_context"]["sequence_length"])
    scorer = MixScorer(adapter, teacher, specs, coef, chunk=int(sel["head_chunk"]), max_length=ctx)
    skip_r = M.skip_set(segs, {}, kept)
    g1 = checked(scorer.measure(skip_r), "J(R) by bypass, first", rel)          #: 4.
    g2 = checked(scorer.measure(skip_r), "J(R) by bypass, second", rel)
    rep = {"first": g1, "second": g2, "equal_bit_for_bit": g1["J"] == g2["J"]}
    rec["gates"]["repeatability"] = rep
    write_json(records(out) / "gates.json", rec["gates"])
    if not rep["equal_bit_for_bit"]:
        raise Stop("STOPPED_NOT_REPRODUCIBLE", f"J(R) by bypass {g1['J']!r} then {g2['J']!r}", {"repeatability": rep})
    rm = load_standalone(adapter, r_dir, device)
    sa = MixScorer(adapter, rm, specs, coef, chunk=int(sel["head_chunk"]), max_length=ctx).measure()
    del rm
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    rec["gates"]["reproduction"] = {"bypass": g1, "standalone_R": sa, "dms_recorded_J_of_R": DMS_J_OF_R,
                                    "standalone_minus_bypass": {k: sa[k] - g1[k] for k in M.READING_KEYS},
                                    "bypass_minus_dms_recorded": g1["J"] - DMS_J_OF_R}
    write_json(records(out) / "gates.json", rec["gates"])
    checked(sa, "J(R) of the standalone R init", rel)
    rec["gates"]["cross_execution"] = r_gate(g1["J"], sa["J"], DMS_J_OF_R, xtol)
    write_json(records(out) / "gates.json", rec["gates"])
    if not all(x["within"] for x in rec["gates"]["cross_execution"]):
        raise Stop("STOPPED_CROSS_EXECUTION", "J(R) does not agree across executions within the registered "
                   f"{xtol!r}", {"cross_execution": rec["gates"]["cross_execution"]})
    status.mark("J_GATES_PASSED")
    st = statistics(adapter, teacher, segs, work, out, device, status, run_id)          #: 5.
    rec["statistics"] = st["record"]
    orig, cand, crec = candidates(adapter, teacher, segs, st["stats"])                   #: 6.
    write_json(records(out) / "candidates.json", {str(k): v for k, v in crec.items()})
    status.mark("CANDIDATES_BUILT")
    restored = {}
    sd = records(out) / "steps"
    for p in sorted(sd.glob("*.json")) if sd.is_dir() else ():
        x = json.loads(p.read_text())
        restored[int(x["segment"])] = x
    choices, steps = select(scorer, adapter, teacher, segs, kept, cand, orig, out, status, tol, restored, g1["J"],
                            rel=rel)
    rec["steps"] = steps
    final_slots = M.slots(segs, choices, kept)                                          #: 8.
    ckpt = Path(work) / "final"
    shutil.rmtree(ckpt, ignore_errors=True)
    ckpt.mkdir(parents=True)
    child = keep_blocks(adapter, teacher, final_slots, seed=seed)
    adapter.save(getattr(child, "model", child), str(ckpt))
    n_params = int(sum(p.numel() for p in child.parameters()))
    del child
    fm = load_standalone(adapter, ckpt, device)
    fin = MixScorer(adapter, fm, specs, coef, chunk=int(sel["head_chunk"]), max_length=ctx).measure()
    del fm
    inc = M.increments(g1["J"], steps)
    sep = next((s for s in steps if s["kind"] == "separate"), None)
    rec["final"] = {"slots": final_slots, "n_layers": len(final_slots), "num_parameters": n_params,
                    "mapping": M.mapping(segs, choices, kept), "choices": {str(k): v for k, v in choices.items()},
                    "files_sha256": {n: sha256_file(ckpt / n) for n in ("model.safetensors", "config.json")},
                    "J_standalone": fin, "J_increment_over_R": fin["J"] - g1["J"], "increments": inc,
                    "standalone_minus_last_chosen": fin["J"] - inc["last_chosen_J"],
                    "separate_segment": ({"segment": sep["segment"], "choice": sep["choice"],
                                          "increment": sep["J"][sep["choice"]] - sep["J"]["Keep"],
                                          "layers": 17 if sep["choice"] != "Keep" else 16} if sep else None),
                    "all_keep": all(c == "Keep" for c in choices.values())}

    def is_r() -> dict:
        from safetensors.torch import load_file
        a, b = load_file(str(ckpt / "model.safetensors")), load_file(str(r_dir / "model.safetensors"))
        return {"tensor_for_tensor": set(a) == set(b) and all(torch.equal(a[n], b[n]) for n in a),
                "file_sha256_equal": rec["final"]["files_sha256"]["model.safetensors"] == ini["model_safetensors_sha256"]}

    return finish(rec, fin, g1["J"], inc, cons, out, status, is_r,
                  lambda: put_init(adapter, ckpt, trec, rec, out, work, run_id, status))


def finish(rec: dict, fin: dict, j_r: float, inc: dict, cons: dict, out: Path, status: Status, is_r, upload) -> dict:
    """Step 8's verdict: the final reading valid and both cross-execution comparisons within the registered bound,
    else REFUSED_CROSS_EXECUTION (or STOPPED_INVALID_READING) -- before anything is uploaded. Then R itself
    (``is_r``: tensor for tensor) when every segment keeps Keep, else ``upload`` (the relay put and hand-off)."""
    checked(fin, "J(v1.1-mix) of the standalone final", cons["decomposition_rel"])
    rec["final"]["cross_execution"] = final_gate(j_r, inc, fin["J"], cons["cross_execution_abs"])
    if not all(x["within"] for x in rec["final"]["cross_execution"]):
        raise Stop("REFUSED_CROSS_EXECUTION", "the saved and reloaded student's J does not agree with the selection's "
                   f"within the registered {cons['cross_execution_abs']!r}; nothing uploaded",
                   {"cross_execution": rec["final"]["cross_execution"]})
    if rec["final"]["all_keep"]:
        rec["final"]["is_R"] = is_r()
        rec["status"] = "COMPLETE" if rec["final"]["is_R"]["tensor_for_tensor"] else "INCOMPLETE"
    else:
        rec["final"]["init_record"] = upload()
        rec["status"] = "COMPLETE" if rec["final"]["init_record"]["status"] == "COMPLETE" else "INCOMPLETE"
    rec["finished_utc"] = utc()
    write_json(Path(out) / M.ARM / "selection_record.json", rec)
    status.mark(f"SELECTION_{rec['status']}")
    return rec


def put_init(adapter, ckpt: Path, trec: dict, rec: dict, out: Path, work: Path, run_id: str, status: Status) -> dict:
    """The selected init's record (written before the upload), the relay put and the hand-off: DMS's own calls
    (`inits.put`, `inits.hand_off`) under ``depth_margin_mix/init/<artifact digest[:16]>``."""
    from aadistill.initialization.specs.artifact import identify_checkpoint
    from transformers import AutoConfig
    from stages.depth_margin_selection import inits as I
    p = Path(out) / M.ARM / "init_record.json"
    spec = adapter.spec_from_config(AutoConfig.from_pretrained(str(ckpt)))
    ident = identify_checkpoint(ckpt, adapter=adapter, spec=spec, num_parameters=adapter.param_count(spec))
    files = {n: sha256_file(ckpt / n) for n in I.FILES}
    r = {"schema": "aadistill.stage1.depth_margin_mix.init/v1", "status": "BUILT", "arm": M.ARM,
         "mix": {"choices": rec["final"]["choices"], "slots": rec["final"]["slots"], "mapping": rec["final"]["mapping"],
                 "base_init_sha256": rec["gates"]["base"]["sha256"], "design_sha256": rec["design_sha256"],
                 "statistics_sha256": rec["statistics"]["tensors_sha256"]},
         "root_teacher": rec["teacher"], "teacher": trec,
         "checkpoint": {"slots": rec["final"]["slots"], "files_sha256": files,
                        "bytes": {n: (ckpt / n).stat().st_size for n in I.FILES},
                        "artifact_digest": ident.artifact_digest, "config_sha256": ident.config_sha256,
                        "num_parameters": ident.num_parameters, "arch_signature": ident.arch_signature},
         "relay": {}, "authorizes": "nothing"}
    write_json(p, r)
    status.mark("INIT_BUILT")
    r["relay"]["init"] = I.put(r, ckpt, Path(work), run_id)
    r["status"] = "ON_RELAY"
    write_json(p, r)
    status.mark("INIT_ON_RELAY")
    r["relay"]["init"]["handoff"] = I.hand_off(r, Path(work), run_id)
    if r["relay"]["init"]["handoff"].get("verified") is True:
        r["status"] = "COMPLETE"
    write_json(p, r)
    return {"status": r["status"], "path": str(p), "artifact_digest": ident.artifact_digest,
            "model_safetensors_sha256": files["model.safetensors"]}


def completion_problems(out: Path, d: dict | None = None) -> dict:
    """The secured ``out`` -> {what: why unfinished}; empty = complete. Every verdict is derived again from the
    recorded numbers and the design's registered bounds, never read from a recorded flag."""
    p = Path(out) / M.ARM / "selection_record.json"
    if not p.is_file():
        return {"selection_record": "absent"}
    r = json.loads(p.read_text())
    if r.get("status") != "COMPLETE":
        return {"selection_record": f"status {r.get('status')}"}
    cons = M.consistency(d)
    rel, xtol = cons["decomposition_rel"], cons["cross_execution_abs"]
    bad = {}
    if len(r.get("steps") or []) != len(r.get("segments") or []) or not r.get("segments"):
        bad["steps"] = "not every segment decided"
    g, f = r.get("gates") or {}, r.get("final") or {}
    readings = {"J(R) first": (g.get("repeatability") or {}).get("first"),
                "J(R) second": (g.get("repeatability") or {}).get("second"),
                "J(R) standalone": (g.get("reproduction") or {}).get("standalone_R"),
                "final standalone": f.get("J_standalone")}
    for st in r.get("steps") or []:
        for c in M.CANDIDATES:
            try:
                readings[f"segment {st['segment']} {c}"] = {k: st[k][c] for k in M.READING_KEYS}
            except (KeyError, TypeError):
                readings[f"segment {st.get('segment') if isinstance(st, dict) else st} {c}"] = None
    for name, x in readings.items():
        probs = M.reading_problems(x, rel) if isinstance(x, dict) else ["absent"]
        if probs:
            bad[f"reading:{name}"] = probs
    rx, fx = g.get("cross_execution") or [], f.get("cross_execution") or []
    if len(rx) != 2 or len(fx) != 2:
        bad["cross_execution"] = f"{len(rx)} R and {len(fx)} final comparisons recorded; 2 and 2 are registered"
    if isinstance(readings["J(R) first"], dict) and isinstance(readings["J(R) standalone"], dict) and \
            isinstance(readings["final standalone"], dict) and isinstance(f.get("increments"), dict):
        j_r = float(readings["J(R) first"]["J"])
        want = r_gate(j_r, float(readings["J(R) standalone"]["J"]), DMS_J_OF_R, xtol) + \
            final_gate(j_r, f["increments"], float(readings["final standalone"]["J"]), xtol)
        for x in want:
            if not x["within"]:
                bad[f"cross_execution:{x['name']}"] = f"|{x['a']!r} - {x['b']!r}| = {x['abs_diff']!r} > {xtol!r}"
        last = r["steps"][-1] if r.get("steps") else None
        if last and float(f["increments"].get("last_chosen_J", float("nan"))) != float(last["J"][last["choice"]]):
            bad["increments"] = "the recorded last chosen J is not the last step's"
    if not f.get("all_keep"):
        ip = Path(out) / M.ARM / "init_record.json"
        if not ip.is_file() or json.loads(ip.read_text()).get("status") != "COMPLETE":
            bad["init"] = "the selected init is not COMPLETE on the relay"
    elif not (f.get("is_R") or {}).get("tensor_for_tensor"):
        bad["is_R"] = "every segment kept Keep but the final is not R tensor for tensor"
    return bad


def check_only(work: Path) -> dict:
    """$0: the design's pins, the base as the baseline resolves it, the segments, the data contract and the
    materialization of the frozen pairs -- nothing is loaded."""
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.common import design as dms_design
    from stages.depth_margin_selection.pairs import load_items
    d, dms = M.design(), dms_design()
    ini = M.base()
    segs = M.segments(ini["kept_layers"])
    fz = frozen_path(dms)
    C.require(load_items(), fz)
    _items, specs, _coef, _w, summary = R.materialize(fz, formal=True)
    return {"tolerance": M.tolerance(d), "consistency": M.consistency(d),
            "base": {k: ini[k] for k in ("model_safetensors_sha256", "artifact_digest", "kept_layers")},
            "segments": [{k: s[k] for k in ("k", "kind", "group", "removed_1_based")} for s in segs],
            "segment_problems": M.segment_problems(segs, d), "rows": len(specs),
            "materialization": {k: summary[k] for k in summary if k in ("weights_sha256", "turns", "rows")},
            "layers": {"all_keep": len(M.slots(segs, {}, ini["kept_layers"])),
                       "separate_merged": len(M.slots(segs, {s["k"]: "Alpha" for s in segs}, ini["kept_layers"]))}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    out, work, status = Path(a.out), Path(a.work), Status(Path(a.status))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if a.check_only:
        print(json.dumps(check_only(work), indent=1, default=str))
        return 0
    try:
        if a.resume:
            got = restore(Path(a.resume), out)
            status.mark(f"RESUMED_{len(got)}")
        rec = run(out, work, a.device, status, a.run_id)
        #: the session wrapper's terminal contract (`depth_merge.session`): ALL_DONE on success, else RUN_FAILED --
        #: without one it appends RUN_FAILED itself (attempt 2, dms_mix_select_20261208_204404, COMPLETE but marked so)
        status.mark("ALL_DONE" if rec.get("status") == "COMPLETE" else "RUN_FAILED")
        return 0 if rec.get("status") == "COMPLETE" else 1
    except Exception as e:                                           # noqa: BLE001
        write_json(out / M.ARM / "error.json", {"error": repr(e), "traceback": traceback.format_exc(), "utc": utc()})
        status.mark("DRIVER_FAILED")
        status.mark("RUN_FAILED")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
