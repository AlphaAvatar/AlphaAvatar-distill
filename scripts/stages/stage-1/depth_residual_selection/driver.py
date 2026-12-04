#!/usr/bin/env python3
"""On-pod driver of the selection session (``drs_select``): the residual greedy search 36 -> 16 and its
initialization, each product persisted the moment it exists and reused on a takeover.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1 /opt/train/bin/python \\
        scripts/stages/stage-1/depth_residual_selection/driver.py --run-id <id> --out <evidence> --work <dir> \\
        --status <file> --device cuda [--resume <earlier attempt's secured evidence archive>]

Order, each step refusing before the expensive one after it:

1. ``--resume``: an earlier attempt's journal, its per-round sums and the init record copied into ``out`` (never over
   a file).
2. The calibration stream (`data.load`): the items file, D's packing identity and counts, the frozen weights -- all
   before any teacher is loaded.
3. The teacher actually staged (`teacher.load`: every shard and config / tokenizer file against the pinned identity;
   bf16, SDPA attention, no cache).
4. The equivalence preflight (`preflight`): on the first packed row, the cached window output of a first, a middle
   and a last candidate of the full teacher, and of a middle candidate after one removal, each equal BIT FOR BIT to
   the same output from a full bypass forward of the model; refused otherwise.
5. The search (`search.run`): every committed round persisted with its sums; a restart replays the journal of the
   same identity after the greedy-rule check, re-scores the last replayed choice exactly, and continues.
6. The initialization (`inits`): reused when the secured record is COMPLETE for this search; otherwise built from the
   teacher (only when its weights are not already on this pod), described with its per-tensor digests BEFORE the
   upload, put on the relay with a verified download, handed off; COMPLETE only then.
7. Diagnostics, never a gate: the response preference margin of the full teacher and of the selected student by pair
   type (depth_margin_selection's frozen dms_pref@v1 pairs and scorer), reported apart.
8. ``selection.json`` and ``report.json`` (COMPLETE when the init is), ``MARKER:ALL_DONE``.

Nothing here trains, evaluates or touches eval-set-1.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_residual_selection.common import ARM, REPO, DRSError, design, rel, sha256_file  # noqa: E402

SCHEMA = "aadistill.stage1.depth_residual_selection.selection_report/v1"
#: every file whose code decides a score, a choice or an initialization (the search identity binds their bytes)
CODE = ("src/aadistill/initialization/statistics/window_residual.py",
        "src/aadistill/initialization/statistics/contribution.py",
        "src/aadistill/initialization/adapters/qwen3.py",
        "src/aadistill/initialization/specs/arch.py",
        "src/aadistill/initialization/calibration/packing.py",
        "src/aadistill/initialization/calibration/items.py",
        "src/aadistill/initialization/scoring/positions.py",
        "src/aadistill/initialization/planning/frozen_mapping.py",
        "scripts/stages/stage-1/depth_margin_selection/rows.py",
        "scripts/stages/stage-1/depth_margin_selection/contract.py",
        "scripts/stages/stage-1/depth_margin_selection/pairs.py",
        "scripts/stages/stage-1/depth_margin_selection/teacher.py",
        "scripts/stages/stage-1/depth_margin_selection/inits.py",
        "scripts/stages/stage-1/depth_residual_selection/data.py",
        "scripts/stages/stage-1/depth_residual_selection/windows.py",
        "scripts/stages/stage-1/depth_residual_selection/metric.py",
        "scripts/stages/stage-1/depth_residual_selection/search.py",
        "scripts/stages/stage-1/depth_residual_selection/inits.py",
        "scripts/stages/stage-1/depth_residual_selection/teacher.py",
        "scripts/stages/stage-1/depth_residual_selection/driver.py")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Status:
    def __init__(self, path: Path):
        self.path = Path(path)

    def mark(self, m: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)


def write_json(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(p)


#: what a takeover restores: the journal, its sums and the init record (paths relative to ``out``)
RESTORED = ("journals/*.json", "journals/sums/*.pt", "inits/*.json")


def restore(src: Path, out: Path) -> list[str]:
    """An earlier attempt's secured journal, sums and init record into ``out`` (never over a file)."""
    src = Path(src)
    if src.is_file():
        tmp = out.parent / "resume_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(tmp, filter="data")
        src = tmp
    got = []
    for pat in RESTORED:
        sub = pat.rsplit("/", 1)[0]
        name = pat.rsplit("/", 1)[1]
        for p in sorted(src.rglob(name)):
            if not str(p.parent).endswith(sub):
                continue
            dest = out / sub / p.name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
                got.append(f"{sub}/{p.name}")
    return got


def compute_conditions(device: str) -> dict:
    """The execution conditions that can change a forward's numbers: library and toolkit versions, the GPU model,
    the SDPA backends allowed, TF32 and float32 matmul precision, the determinism settings. Nothing that does not
    change the computation (a pod id, a time, a device ordinal) is here."""
    import torch
    import transformers
    c = {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
         "device_type": "cuda" if str(device).startswith("cuda") else "cpu",
         "float32_matmul_precision": torch.get_float32_matmul_precision(),
         "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
         "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
         "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
         "cudnn_benchmark": bool(torch.backends.cudnn.benchmark)}
    b = torch.backends.cuda
    c["sdpa"] = {"flash": bool(b.flash_sdp_enabled()), "mem_efficient": bool(b.mem_efficient_sdp_enabled()),
                 "math": bool(b.math_sdp_enabled()),
                 "cudnn": bool(b.cudnn_sdp_enabled()) if hasattr(b, "cudnn_sdp_enabled") else None}
    if c["device_type"] == "cuda":
        c.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    else:
        c.update(gpu=None, cuda=None, cudnn=None)
    return c


def identity_terms(summary: dict, teacher: dict, device: str, d: dict) -> dict:
    """What every journal round is bound to: the metric and its numerical rules, the data (items, packing, weights,
    positions), the teacher as loaded, the code's bytes and the execution conditions that can change the numbers
    (`compute_conditions`); a takeover under any other value of any of them is refused."""
    from stages.depth_residual_selection import metric as M
    return {"metric": M.RULES,
            "data": {"items_sha256": d["calibration"]["items_sha256"],
                     "packing_identity": summary["packing"]["packing_identity"],
                     "weights_sha256": summary["weights_sha256"], "scored_positions": summary["scored_positions"],
                     "positions_rule": summary["positions_rule"]},
            "teacher": {k: teacher[k] for k in ("root_teacher_id", "root_teacher_sha256", "files_sha256")},
            "code": {p: sha256_file(REPO / p) for p in CODE},
            "execution": {**compute_conditions(device), "dtype": "bfloat16",
                          "attention": teacher["loaded"]["attention"],
                          "max_length": int(d["calibration"]["forward_context"]["sequence_length"]),
                          "keep": int(d["selection"]["keep"])}}


def execution_conditions(model, device: str) -> dict:
    """`compute_conditions` with the model's actual forward dtype and attention (the evidence records)."""
    return {**compute_conditions(device), "forward_dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
            "attention": getattr(model.config, "_attn_implementation", None)}


def _difference(cached, full, again_cached, again_full) -> dict:
    """How two outputs that should be identical differ, and which reading the evidence supports: the same path not
    repeating itself (execution-path nondeterminism), differences within twice eps(dtype) x the local magnitude -- an
    APPROXIMATE rounding scale, not a strict ULP count -- (floating-point rounding scale: the replay took another
    kernel path), or larger (the bypass or the replay computes something else: an implementation suspect). Evidence
    for review; the gate stays bitwise."""
    import torch
    a, b = cached.double(), full.double()
    d = (a - b).abs()
    #: an approximate rounding scale (eps x magnitude), not a strict ULP count
    ulp = torch.finfo(cached.dtype).eps * torch.maximum(a.abs(), b.abs()).clamp_min(torch.finfo(cached.dtype).tiny)
    n = int((d > 0).sum())
    within = bool((d <= 2 * ulp).all())
    repeats = {"cached_repeats_bitwise": bool(torch.equal(cached, again_cached)),
               "full_repeats_bitwise": bool(torch.equal(full, again_full))}
    if not all(repeats.values()):
        reading = "execution_path_nondeterminism"
    elif within:
        reading = "floating_point_rounding_scale"
    else:
        reading = "implementation_suspect"
    return {"elements_differing": n, "elements": int(d.numel()), "max_abs_diff": float(d.max()),
            "max_diff_in_rounding_scale": float((d / ulp).max()), "within_two_rounding_scales": within,
            "rounding_scale": "eps(dtype) x the local magnitude: an APPROXIMATE rounding scale, not a strict ULP count",
            **repeats, "reading": reading}


def preflight(adapter, model, rows, device: str) -> dict:
    """The cached window computation against full bypass forwards on the first packed row, BITWISE. A mismatch
    is recorded with its differences, a reading of them and the execution conditions, and refuses the session; the
    standard is never relaxed here."""
    import torch
    from aadistill.initialization.statistics import window_residual as WR
    from stages.depth_residual_selection import windows as W
    n = len(adapter.blocks(model))
    ids = torch.tensor([rows[0].ids], dtype=torch.long, device=device)

    def fwd():
        return adapter.final_hidden_states(model, ids)
    mid = n // 2
    cases = [(frozenset(), 0), (frozenset(), mid), (frozenset(), n - 1), (frozenset({mid}), mid + 1)]
    out = []
    with torch.no_grad():
        for skip, b in cases:
            surv = [i for i in range(n) if i not in skip]
            w = W.window_for(surv, b)
            with WR.captured_block_io(model, skip) as store:
                fwd()
            cached = WR.window_output_without(fwd, model, skip, w, store)
            full = WR.bypassed_window_output(fwd, model, skip, w)
            row = {"removed": sorted(skip), "candidate": b, "window": list(w.path),
                   "bitwise_equal": bool(torch.equal(cached, full))}
            if not row["bitwise_equal"]:
                again_c = WR.window_output_without(fwd, model, skip, w, store)
                again_f = WR.bypassed_window_output(fwd, model, skip, w)
                row["difference"] = _difference(cached, full, again_c, again_f)
            out.append(row)
            del store, cached, full
    doc = {"row": 0, "tokens": len(rows[0].ids), "cases": out, "ok": all(c["bitwise_equal"] for c in out),
           "standard": "bitwise (torch.equal) between the cached window output and a full bypass forward",
           "execution": execution_conditions(model, device)}
    return doc


def margin_diagnostic(adapter, model, removed: list[int]) -> dict:
    """The response preference margin (depth_margin_selection's dms_pref@v1 pairs and scorer) of the full teacher
    and of the selected student, by pair type. Reported, never a gate, never read as a correct-answer margin."""
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import driver as DD
    from stages.depth_margin_selection import rows as DR
    from stages.depth_margin_selection import search as DS
    from stages.depth_margin_selection.pairs import load_items
    d = __import__("stages.depth_margin_selection.common", fromlist=["design"]).design()
    fz = DD.frozen_path(d)
    C.require(load_items(), fz)
    items, specs, coef, _w, summary = DR.materialize(fz, formal=True)
    sc = DS.MarginScorer(adapter, model, specs, coef, chunk=int(d["selection"]["head_chunk"]),
                         max_length=int(d["calibration"]["forward_context"]["sequence_length"]))
    groups = DD.pair_type_groups(items, fz)
    return {"metric": "response preference margin (dms_pref@v1 pairs; depth_margin_selection's scorer)",
            "frozen_sha256": sha256_file(fz), "turns_by_type": {g: len(v) for g, v in groups.items()},
            "full": sc.objective_by(groups), "residual": sc.objective_by(groups, frozenset(removed)),
            "role": "diagnostic only: never searched, never a gate on training"}


def tensor_digests(ckpt: Path) -> dict:
    from aadistill.initialization.planning.frozen_mapping import tensor_sha256
    from safetensors import safe_open
    out = {}
    with safe_open(str(Path(ckpt) / "model.safetensors"), framework="pt") as f:
        for k in sorted(f.keys()):
            out[k] = tensor_sha256(f.get_tensor(k))
    return out


def init_for(search, out, work, model, adapter, trec, run_id, status) -> dict:
    from stages.depth_residual_selection import inits as I
    p = out / "inits" / f"init_record_{ARM}.json"
    rec = I.read(p)
    st = I.state(rec, search)
    ckpt = Path(work) / "init" / ARM
    if st == "complete":
        return {"status": "COMPLETE", "reused": True, "record": str(p)}
    if st in ("none", "other"):
        I.build(adapter, model, search["kept"], ckpt, seed=int(design()["selection"]["init_seed"]))
        rec = I.describe(ARM, search, ckpt, trec, adapter)
        rec["checkpoint"]["tensor_sha256"] = tensor_digests(ckpt)
        I.write(p, rec)                                          #: the descriptor before the risky step
        status.mark(f"INIT_BUILT_{ARM}")
    elif st == "built" and not I.local_matches(rec, ckpt):
        held = I.relay_holds(rec)                         #: an upload that finished before the attempt was lost
        if held is not None:
            rec["relay"]["init"] = held
            rec["status"] = "ON_RELAY"
            I.write(p, rec)
            status.mark(f"INIT_RECOVERED_ON_RELAY_{ARM}")
        else:
            I.build(adapter, model, search["kept"], ckpt, seed=int(design()["selection"]["init_seed"]))
            if not I.local_matches(rec, ckpt):
                raise DRSError(f"{ARM}: the rebuilt init is not the recorded one")
    if rec["status"] == "BUILT":
        rec["relay"]["init"] = I.put(rec, ckpt, Path(work), run_id)
        rec["status"] = "ON_RELAY"
        I.write(p, rec)
        status.mark(f"INIT_ON_RELAY_{ARM}")
    rec["relay"]["init"]["handoff"] = I.hand_off(rec, Path(work), run_id)
    if rec["relay"]["init"]["handoff"].get("verified") is True:
        rec["status"] = "COMPLETE"
    I.write(p, rec)
    return {"status": rec["status"], "reused": st != "none", "record": str(p)}


def run(out: Path, work: Path, device: str, status: Status, run_id: str) -> dict:
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_residual_selection import data as DA
    from stages.depth_residual_selection import metric as M
    from stages.depth_residual_selection import search as S
    from stages.depth_residual_selection import teacher as T
    d = design()
    items, rows, w, m, summary = DA.load()                       #: 2. before any teacher is loaded
    write_json(out / "materialization.json", summary)
    register_builtin_adapters()
    adapter = get_adapter("qwen3")
    model, trec = T.load(device)                                 #: 3.
    status.mark("TEACHER_LOADED")
    pf = out / "preflight.json"
    pdoc = preflight(adapter, model, rows, device)                #: 4.
    write_json(pf, pdoc)
    if not pdoc["ok"]:
        status.mark("PREFLIGHT_MISMATCH")
        raise DRSError(f"the cached window computation is not bitwise the bypass forward: {pdoc['cases']}")
    status.mark("PREFLIGHT_OK")
    terms = identity_terms(summary, trec, device, d)
    ident = S.identity(terms)
    scorer = M.ResidualScorer(adapter, model, rows, w, m, device=device, domains=DA.domains(items),
                              teacher_sha256=trec["root_teacher_sha256"],
                              item_ids={i: it["item_id"] for i, it in enumerate(items)})
    j = out / "journals" / "journal_residual.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = S.run(scorer, j, ident, keep=int(d["selection"]["keep"]),       #: 5.
                    on_round=lambda r: status.mark(f"ROUND_residual_{r['round']}"))
    except M.NumericalRefusal as exc:
        done = json.loads(j.read_text())["rounds"] if j.is_file() else []
        write_json(out / "refusal.json", {**exc.record, "round": len(done), "rounds_committed": len(done),
                                          "journal": str(j), "identity_sha256": ident["identity_sha256"],
                                          "execution": execution_conditions(model, device), "utc": utc()})
        status.mark("NUMERICAL_REFUSAL")
        raise
    search = {**res, "identity_sha256": ident["identity_sha256"], "journal": rel(j) if j.is_relative_to(REPO)
              else str(j), "journal_sha256": sha256_file(j)}
    report = {"run_id": run_id, "teacher": trec, "preflight": rel(pf) if pf.is_relative_to(REPO) else str(pf),
              "search": {"arm": ARM, "kept": res["kept"], "removal_order": res["removal_order"],
                         "rounds_resumed": res["rounds_resumed"], "resume_anchor": res["resume_anchor"],
                         "identity_sha256": ident["identity_sha256"]}}
    write_json(out / "selection.json", report["search"])
    report["init"] = init_for(search, out, work, model, adapter, trec, run_id, status)  #: 6.
    try:                                                          #: 7. a diagnostic never fails the session
        diag = margin_diagnostic(adapter, model, res["removal_order"])
    except Exception as exc:  # noqa: BLE001
        diag = {"error": f"{type(exc).__name__}: {exc}"}
    write_json(out / "response_preference_margin.json", diag)
    report["status"] = "COMPLETE" if report["init"]["status"] == "COMPLETE" else "INCOMPLETE"
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    status, out = Status(Path(a.status)), Path(a.out)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    try:
        restored = restore(Path(a.resume), out) if a.resume else []
        status.mark("SELECTION_STARTED")
        rep = run(out, Path(a.work), a.device, status, a.run_id)
        rep.update(schema=SCHEMA, restored=restored, finished_utc=utc())
        write_json(out / "report.json", rep)
        status.mark("ALL_DONE" if rep["status"] == "COMPLETE" else "RUN_FAILED")
        return 0 if rep["status"] == "COMPLETE" else 1
    except Exception as exc:  # noqa: BLE001
        write_json(out / "error.json", {"error": f"{type(exc).__name__}: {exc}",
                                        "traceback": traceback.format_exc()[-8000:], "utc": utc()})
        status.mark("RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
