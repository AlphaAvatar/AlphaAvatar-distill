#!/usr/bin/env python3
"""On-pod driver of the margin-retention diagnostic (session kind ``dms_margin_diag``; design
``configs/stages/stage-1/depth_margin_selection/margin_diag_design.json``).

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1 \\
        /opt/train/bin/python scripts/stages/stage-1/depth_margin_selection/margin_diag_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda [--session-deadline-utc T] [--resume <secured>]

    # $0 on the dev box: the design, the data contract and the materialization (nothing loaded or fetched)
    ... margin_diag_driver.py --check-only --out <s>/out --work <s>/w --status <s>/st

What runs, in order:

1. the data contract (`contract.require`) and the frozen pairs materialized (`rows.materialize(formal=True)`), refused
   unless the summary equals the selection's recorded materialization key for key;
2. for each model of the design, in its order (R's init, v1.1-mix's init, then the three finals), unless a restored
   record of it is valid: the deadline check; its files fetched from the relay record the design names, each re-hashed;
   a final's ``run_completion.json`` read (every step completed); the standalone bf16 load (`mix_driver.load_standalone`,
   the selection's own) and every loaded tensor compared with its file tensor cast to bf16; two readings with
   `DiagScorer` (`MixScorer.measure`'s loop, each response's sum also kept per item), equal bit for bit, each valid
   (`mix.reading_problems`) and split exactly into per-item terms; for an init, its J, P and Q within the registered
   cross-execution bound of the selection's recorded reading -- else a science stop BEFORE any final is fetched;
   ``margin_diag/records/<key>.json`` written; the model and its files freed;
3. ``margin_diag/report.json``: COMPLETE when every model's record is valid (`margin_diag.model_problems`).

Nothing is uploaded and the teacher is never loaded. A science stop (STOPPED_* ) writes ``records/stop.json`` and exits
1: a deterministic reading, never retried unchanged. STOPPED_DEADLINE leaves every measured model secured; a later
attempt (``--resume``) measures only the rest.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import shutil
import sys
import tarfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection import margin_diag as MD  # noqa: E402
from stages.depth_margin_selection import mix_driver as MXD  # noqa: E402
from stages.depth_margin_selection.common import DMSError, sha256_file  # noqa: E402
from stages.depth_margin_selection.driver import Status, frozen_path, utc, write_json  # noqa: E402

RECORD_SCHEMA = "aadistill.stage1.depth_margin_selection.margin_diagnostic.model/v1"
#: the deadline check: the planning rate before this session has measured a fetch, the reserve kept before the billed
#: window's deadline (securing the evidence and the wrapper's terminal path), and one model's load and two readings
FIRST_RATE_BYTES_PER_S = 20e6
RESERVE_S = 600.0
MODEL_WORK_S = 300.0


class Stop(DMSError):
    def __init__(self, status: str, why: str, evidence: dict | None = None):
        super().__init__(why)
        self.status, self.why, self.evidence = status, why, evidence or {}


class DiagScorer(MXD.MixScorer):
    """`MixScorer.measure` with each response's log-probability sum also accumulated per (item, sign): the same
    forwards, and J, P, Q, A summed from the same float64 terms in the same order as `measure` (so J is that reading)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n = collections.Counter()
        for sp, _c in self.rows:
            for o, r in zip(sp.owners, sp.responses):
                self.n[o] += r.n

    def measure_items(self) -> tuple[dict, dict]:
        import torch
        from aadistill.initialization.statistics.contribution import bypassed_blocks
        from aadistill.initialization.statistics.response_margin import response_logprob_sums
        t0 = time.time()
        j = p = q = a = 0.0
        sums, terms = collections.defaultdict(float), collections.defaultdict(float)
        with torch.no_grad(), bypassed_blocks(self.model, set()):
            for sp, c in self.rows:
                ids = torch.tensor([sp.ids], dtype=torch.long, device=self.device)
                s = response_logprob_sums(self.adapter, self.model, ids, sp.branches, sp.responses, chunk=self.chunk,
                                          max_length=self.max_length, device=self.device)
                cc = torch.tensor(c, dtype=torch.float64, device=s.sums.device)
                raw = s.sums.to(torch.float64)
                t = cc * raw
                j += float(t.sum())
                p += float(t[cc > 0].sum())
                q -= float(t[cc < 0].sum())
                a += float(t.abs().sum())
                for o, x, y in zip(sp.owners, raw.tolist(), t.tolist()):
                    sums[o] += x
                    terms[o] += y
        return ({"J": j, "P": p, "Q": q, "A": a, "seconds": round(time.time() - t0, 1)},
                {"sums": dict(sums), "terms": dict(terms)})


def per_item(items: list, w: dict, n: collections.Counter, one: dict, two: dict) -> list[dict]:
    """Each materialized item's two responses: scored count, log-probability sum, length-normalised score s, weighted
    term, and whether the second reading's sums equal the first's bit for bit."""
    out = []
    for i, it in enumerate(items):
        sp, sn = one["sums"][(i, +1)], one["sums"][(i, -1)]
        out.append({"i": i, "item_id": it["item_id"], "w": w[i], "n_pos": n[(i, +1)], "n_neg": n[(i, -1)],
                    "sum_pos": sp, "sum_neg": sn, "s_pos": sp / n[(i, +1)], "s_neg": sn / n[(i, -1)],
                    "t_pos": one["terms"][(i, +1)], "t_neg": one["terms"][(i, -1)],
                    "repeat_equal": two["sums"][(i, +1)] == sp and two["sums"][(i, -1)] == sn})
    return out


# ---- the model ------------------------------------------------------------------------------------------------------

def fetch(m: dict, work: Path, timeout_s: float) -> dict:
    """The model's files from the relay record the design names into ``work/<key>``, each re-hashed (`relay.get`)."""
    from stages.teacher_parent_initialization import relay as R
    src = m["source"]
    rec = {"relay": src["relay"], "prefix": src["prefix"], "files_sha256": src["files_sha256"], "verified": True}
    dest = Path(work) / m["key"]
    t0 = time.time()
    got = R.run_online("get", {"record": rec, "dest": str(dest)}, timeout_s=max(60.0, timeout_s))
    secs = time.time() - t0
    if not got.get("verified"):
        raise DMSError(f"{m['key']}: the relay copy did not restore: {str(got)[:400]}")
    for name, want in src["files_sha256"].items():
        if sha256_file(dest / name) != want:
            raise DMSError(f"{m['key']}: {name} is not the design's bytes")
    nbytes = sum((dest / k).stat().st_size for k in src["files_sha256"])
    return {"dir": dest, "seconds": round(secs, 1), "bytes": nbytes, "files": got.get("files")}


def identity(m: dict, d: Path, model) -> dict:
    """The loaded student: 16 layers, the registered parameter count, every tensor its file's cast to bf16 (the tied
    head included); a final's run_completion read."""
    import torch
    from safetensors import safe_open
    sd = model.state_dict()
    names, diff, dtypes = {}, [], set()
    with safe_open(str(d / "model.safetensors"), framework="pt") as fh:      #: one tensor in memory at a time
        for k in fh.keys():
            n = k if k.startswith("model.") else f"model.{k}"               #: a training final / an init's inner names
            names[n] = k
            t = fh.get_tensor(k)
            dtypes.add(str(t.dtype))
            if n not in sd or not torch.equal(sd[n].cpu(), t.to(torch.bfloat16)):
                diff.append(n)
            del t
    missing = sorted(set(sd) - set(names) - {"lm_head.weight"})
    tied = bool(model.config.tie_word_embeddings) and model.lm_head.weight.data_ptr() == \
        model.model.embed_tokens.weight.data_ptr()
    out = {"n_layers": len(model.model.layers), "num_parameters": int(sum(p.numel() for p in model.parameters())),
           "file_dtypes": sorted(dtypes), "loaded_dtype": str(next(model.parameters()).dtype),
           "attention": model.config._attn_implementation, "tensors": len(names), "tied_head": tied,
           "tensors_equal_file_bf16": not diff and not missing and tied, "differing": diff[:6], "missing": missing[:6]}
    if m["stage"] == "final":
        rc = json.loads((d / "run_completion.json").read_text())
        out["run_completion"] = {"completed_all_steps": bool(rc.get("completed_all_steps")) and
                                 rc.get("final_step") == rc.get("planned_total_steps") == 9701,
                                 "final_step": rc.get("final_step"), "planned_total_steps": rc.get("planned_total_steps"),
                                 "finished_utc": rc.get("finished_utc"),
                                 "final_eval": (rc.get("summary") or {}).get("final_eval")}
    return out


def measure(m: dict, adapter, specs, coef, items, w, d: Path, device: str, sel: dict, ctx: int, cons: dict) -> dict:
    import torch
    from stages.depth_margin_selection import mix as MX
    t0 = time.time()
    model = MXD.load_standalone(adapter, d, device)
    load_s = time.time() - t0
    ident = identity(m, d, model)
    if not ident["tensors_equal_file_bf16"] or ident["n_layers"] != 16 or ident["num_parameters"] != 2003851776:
        raise Stop("STOPPED_IDENTITY", f"{m['key']}: the loaded model is not the registered student", ident)
    if m["stage"] == "final" and not ident["run_completion"]["completed_all_steps"]:
        raise Stop("STOPPED_IDENTITY", f"{m['key']}: the final's run_completion does not complete 9,701 steps", ident)
    sc = DiagScorer(adapter, model, specs, coef, chunk=int(sel["head_chunk"]), max_length=ctx)
    r1, one = sc.measure_items()
    r2, two = sc.measure_items()
    n = sc.n
    del model, sc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for name, r in (("first", r1), ("second", r2)):
        bad = MX.reading_problems(r, cons["decomposition_rel"])
        if bad:
            raise Stop("STOPPED_INVALID_READING", f"{m['key']} {name}: {bad}", {"reading": r})
    if any(r1[k] != r2[k] for k in MD.READING_KEYS) or one["sums"] != two["sums"]:
        raise Stop("STOPPED_NOT_REPRODUCIBLE", f"{m['key']}: two readings of one model differ",
                   {"first": r1, "second": r2})
    rows = per_item(items, w, n, one, two)
    rec = {"schema": RECORD_SCHEMA, "key": m["key"], "arm": m["arm"], "stage": m["stage"], "seed": m["seed"],
           "files_sha256": m["source"]["files_sha256"], "identity": ident, "load_seconds": round(load_s, 1),
           "readings": [r1, r2], "items": rows, "utc": utc()}
    bad = MD.model_problems(rec, m, cons, len(items))
    if bad and m.get("reference_reading") and any("is not the recorded" in b for b in bad):
        raise Stop("STOPPED_CROSS_EXECUTION", f"{m['key']}: {bad}", {"reading": r1, "reference": m["reference_reading"]})
    if bad:
        raise Stop("STOPPED_INVALID_READING", f"{m['key']}: {bad}", {"reading": r1})
    return rec


# ---- the run --------------------------------------------------------------------------------------------------------

def write_report(out: Path, rec: dict) -> None:
    """The driver's report, at ``margin_diag/report.json`` (what `margin_diag.completion_problems` reads) and at the
    session level ``report.json``: the runner's teardown gate (`reasoning_inheritance.launch.products_secured`) holds
    the pod unless ``store/out/report.json`` exists. Attempt 1 (dms_margin_diag_20261210_182726) wrote only the
    first; the gate held a pod whose evidence was all secured."""
    write_json(MD.records_dir(out).parent / "report.json", rec)
    write_json(Path(out) / "report.json", rec)


def restore(src: Path, out: Path) -> list[str]:
    """An earlier attempt's secured model records into ``out`` (never over a file)."""
    src = Path(src)
    if src.is_file():
        tmp = Path(out).parent / "resume_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(tmp, filter="data")
        src = tmp
    got = []
    for p in sorted(src.rglob("margin_diag/records/*.json")):
        dest = MD.records_dir(out) / p.name
        if p.name != "stop.json" and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            got.append(p.name)
    return got


def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def run(out: Path, work: Path, device: str, status: Status, run_id: str, deadline: float | None,
        clock=time.time) -> dict:
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.common import design as dms_design
    from stages.depth_margin_selection.pairs import load_items
    d, dms = MD.design(), dms_design()
    cons = d["consistency"]
    rec = {"schema": MD.SCHEMA + ":report", "run_id": run_id, "started_utc": utc(),
           "design_sha256": sha256_file(MD.DESIGN), "deadline_utc": deadline, "models": {}}
    fz = frozen_path(dms)
    C.require(load_items(), fz)                                                   #: 1.
    items, specs, coef, w, summary = R.materialize(fz, formal=True)
    write_json(MD.records_dir(out).parent / "materialization.json", summary)
    want = d["protocol"]["materialization_reference"]["summary"]
    if summary != want:
        raise DMSError(f"the materialization is not the selection's: {sorted(k for k in want if summary.get(k) != want[k])}")
    status.mark("MATERIALIZED")
    register_builtin_adapters()
    adapter = get_adapter("qwen3")
    sel, ctx = dms["selection"], int(dms["calibration"]["forward_context"]["sequence_length"])
    rate = None
    try:
        for m in d["models"]:                                                     #: 2.
            p = MD.records_dir(out) / f"{m['key']}.json"
            if p.is_file():
                old = json.loads(p.read_text())
                bad = MD.model_problems(old, m, cons, len(items))
                if bad:
                    raise DMSError(f"{m['key']}: the restored record is not valid: {bad}")
                rec["models"][m["key"]] = {"status": "RESTORED", "J": old["readings"][0]["J"]}
                status.mark(f"MODEL_RESTORED:{m['key']}")
                continue
            nbytes = sum(int(v) for v in (m["source"].get("bytes") or {}).values()) or 8.1e9
            need = nbytes / (rate or FIRST_RATE_BYTES_PER_S) + MODEL_WORK_S
            left = None if deadline is None else deadline - RESERVE_S - clock()
            if left is not None and need > left:
                raise Stop("STOPPED_DEADLINE", f"{m['key']}: {need:.0f} s needed, {left:.0f} s left before the reserve",
                           {"model": m["key"], "need_s": need, "left_s": left, "rate_bytes_per_s": rate})
            f = fetch(m, work, left if left is not None else 3600.0)
            r = f["bytes"] / max(f["seconds"], 1e-3)
            rate = r if rate is None else min(rate, r)
            status.mark(f"FETCHED:{m['key']}")
            mr = measure(m, adapter, specs, coef, items, w, f["dir"], device, sel, ctx, cons)
            mr["fetch"] = {"seconds": f["seconds"], "bytes": f["bytes"], "files": f["files"]}
            write_json(p, mr)
            shutil.rmtree(f["dir"], ignore_errors=True)
            rec["models"][m["key"]] = {"status": "MEASURED", "J": mr["readings"][0]["J"],
                                       "seconds": mr["readings"][0]["seconds"], "fetch_seconds": f["seconds"]}
            status.mark(f"MODEL_SCORED:{m['key']}")
    except Stop as e:
        rec.update(status=e.status, stop={"why": e.why, "evidence": e.evidence, "utc": utc()}, finished_utc=utc())
        write_json(MD.records_dir(out) / "stop.json", rec["stop"])
        write_report(out, rec)
        status.mark(f"STOP_{e.status}")
        return rec
    bad = {m["key"]: MD.model_problems(json.loads((MD.records_dir(out) / f"{m['key']}.json").read_text()), m, cons,
                                       len(items)) for m in d["models"]}
    rec["status"] = "COMPLETE" if not any(bad.values()) else "INCOMPLETE"
    rec["problems"] = {k: v for k, v in bad.items() if v}
    rec["finished_utc"] = utc()
    write_report(out, rec)
    status.mark(f"DIAGNOSTIC_{rec['status']}")
    return rec


def check_only() -> dict:
    """$0: the design re-derives from its records, the contract and the materialization equal the selection's."""
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.pairs import load_items
    d = MD.design()
    C.require(load_items(), frozen_path())
    _items, specs, _coef, _w, summary = R.materialize(frozen_path(), formal=True)
    want = d["protocol"]["materialization_reference"]["summary"]
    return {"design_rederives": MD.design_doc() == d, "materialization_equal": summary == want, "rows": len(specs),
            "models": [m["key"] for m in d["models"]],
            "bytes": {m["key"]: sum(int(v) for v in (m["source"].get("bytes") or {}).values()) for m in d["models"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--session-deadline-utc", default=None)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    out, work, status = Path(a.out), Path(a.work), Status(Path(a.status))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if a.check_only:
        got = check_only()
        print(json.dumps(got, indent=1, default=str))
        return 0 if got["design_rederives"] and got["materialization_equal"] else 1
    try:
        if a.resume:
            got = restore(Path(a.resume), out)
            status.mark(f"RESUMED_{len(got)}")
        rec = run(out, work, a.device, status, a.run_id, _deadline(a.session_deadline_utc))
        #: the session wrapper's terminal contract (`depth_merge.session.command`): ALL_DONE on success, else RUN_FAILED
        status.mark("ALL_DONE" if rec.get("status") == "COMPLETE" else "RUN_FAILED")
        return 0 if rec.get("status") == "COMPLETE" else 1
    except Exception as e:                                           # noqa: BLE001
        write_json(MD.records_dir(out).parent / "error.json", {"error": repr(e), "traceback": traceback.format_exc(),
                                                               "utc": utc()})
        status.mark("DRIVER_FAILED")
        status.mark("RUN_FAILED")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
