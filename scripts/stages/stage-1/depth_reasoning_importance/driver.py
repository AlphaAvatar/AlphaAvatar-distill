#!/usr/bin/env python3
"""P1's GPU session driver (study P1-DRI): the teacher's gradient importance for every block, its 36 single-block
deletions, the scaled-update check and the geometry diagnostics, on the frozen probe materialization.

    PYTHONPATH=src:scripts .venv/bin/python scripts/stages/stage-1/depth_reasoning_importance/driver.py \\
        --run-id <id> --out <evidence dir> --work <scratch> --status <file> --device cuda [--resume <archive>]

Before any measurement it re-checks, from the pod's own files: the data files against the design's pinned hashes;
every prompt re-rendered with the pod's teacher tokenizer and chat template against the frozen token ids; the
packing re-planned by the core `ForwardContext` against the frozen materialization. Then the units, in the design's
order, each written to ``<out>/records/units/<unit>.json`` the moment it completes (with its identity: the design,
the data, the teacher, `measure.py` and the core modules, the library versions):

* ``teacher`` -- the intact teacher's decisions and residual geometry, and the repeatability checks;
* ``grad__<set>`` -- every decision's importance for every block (one reverse sweep per packed row);
* ``delete__<block>`` -- block bypassed, every set;
* ``scale__<block>__<eps>`` -- the update scaled to 1 - eps, the measurement set.

``--resume`` restores an earlier attempt's secured unit records; a unit whose identity matches is not run again
(the teacher's forward is recomputed for the deletions' KL and must reproduce its recorded margins).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

DESIGN = REPO / "configs/stages/stage-1/depth_reasoning_importance/design.json"
SCHEMA = "aadistill.stage1.depth_reasoning_importance.unit/v1"
SETS = ("measurement", "validation")
IDENTITY_FILES = ("configs/stages/stage-1/depth_reasoning_importance/design.json",
                  "scripts/stages/stage-1/depth_reasoning_importance/measure.py",
                  "src/aadistill/initialization/statistics/layer_importance.py",
                  "src/aadistill/initialization/statistics/contribution.py")


class DriverError(RuntimeError):
    pass


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    """Atomic: the poll never pulls a half-written file ('.'-prefixed temporaries are not pulled)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_text(json.dumps(obj, indent=0, default=str) + "\n")
    os.replace(tmp, path)


class Status:
    def __init__(self, path: Path):
        self.path = Path(path)

    def mark(self, m: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)


def design() -> dict:
    return json.loads(DESIGN.read_text())


def data_dir(d: dict) -> Path:
    return REPO / d["data"]["dir"]


def identity(d: dict) -> dict:
    import torch
    import transformers
    out = {f: sha256_file(REPO / f) for f in IDENTITY_FILES}
    dd = data_dir(d)
    out.update({f"data:{n}": sha256_file(dd / n) for n in ("manifest.json", "items.jsonl", "problems.jsonl")})
    out.update(teacher=f"{d['teacher']['model']}@{d['teacher']['revision']}", dtype=d["teacher"]["dtype"],
               attention=d["teacher"]["attention"], torch=torch.__version__, transformers=transformers.__version__)
    return out


def units_dir(out: Path) -> Path:
    return out / "records" / "units"


def unit_names(d: dict) -> list[str]:
    n = int(d["teacher"]["n_blocks"])
    return (["teacher"] + [f"grad__{s}" for s in SETS] + [f"delete__{b:02d}" for b in range(n)]
            + [f"scale__{b:02d}__{e}" for e in d["taylor_check"]["eps"] for b in range(n)])


def done_units(out: Path, ident: dict) -> dict[str, dict]:
    got = {}
    for p in sorted(units_dir(out).glob("*.json")):
        try:
            r = json.loads(p.read_text())
        except ValueError:
            continue
        if r.get("schema") == SCHEMA and r.get("identity") == ident and r.get("complete") is True:
            got[r["unit"]] = r
    return got


def restore(src: Path, out: Path) -> list[str]:
    """An earlier attempt's secured unit records (a directory or an archive) into ``out`` (never over a file)."""
    src = Path(src)
    if src.is_file():
        tmp = out.parent / "resume_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(tmp, filter="data")
        src = tmp
    got = []
    for p in sorted(src.rglob("records/units/*.json")):
        dest = units_dir(out) / p.name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            got.append(p.name)
    return got


# ---- the pre-measurement checks ($0 on the pod: its own files) ----------------------------------------------------

def check_data(d: dict) -> tuple[dict, dict]:
    dd = data_dir(d)
    pin = d["data_identity"]
    have = {n: sha256_file(dd / n) for n in ("manifest.json", "items.jsonl", "problems.jsonl")}
    bad = {n: (have[n], pin[n]) for n in have if have[n] != pin[n]}
    if bad:
        raise DriverError(f"the probe data is not the design's: {bad}")
    manifest = json.loads((dd / "manifest.json").read_text())
    items = {json.loads(line)["item_id"]: json.loads(line) for line in (dd / "items.jsonl").open()}
    return manifest, items


def check_tokenizer(tok, items: dict) -> dict:
    """Every item re-rendered with the pod's teacher tokenizer and chat template equals its frozen ids."""
    from stages.depth_reasoning_importance import build_data as BDATA
    bad = [i for i, it in items.items()
           if BDATA.render_ids(tok, it["prompt_text"], it["correct_label"]) != it["input_ids"]]
    if bad:
        raise DriverError(f"{len(bad)} prompts do not re-tokenize to their frozen ids on this pod, e.g. {bad[:3]}")
    return {"items_retokenized": len(items), "identical": True}


def check_materialization(d: dict, manifest: dict, items: dict) -> dict:
    from stages.depth_reasoning_importance import build_data as BDATA
    again = BDATA.materialize(list(items.values()), d)
    if again != manifest["materialization"]:
        raise DriverError("the packing re-planned on the pod is not the frozen materialization")
    return {"replanned": True, "passes": sorted(again["passes"])}


# ---- the run ------------------------------------------------------------------------------------------------------

def readout_gate(d: dict, teacher: dict, items: dict, label_ids: tuple[int, int]) -> dict:
    """The design's pre-registered readout validity gate on the intact teacher, per set: the mean probability of the
    two label tokens at the decision positions and the share of decisions whose top-1 token is a label. A readout
    that fails it does not measure the decision; nothing more is run on it."""
    g = d["readout_gate"]
    out = {"thresholds": g, "sets": {}}
    for s in SETS:
        xs = [x for i, x in teacher.items() if items[i]["split"] == s]
        pab = sum(x["p_ab"] for x in xs) / len(xs)
        top = sum(x["top1"] in label_ids for x in xs) / len(xs)
        out["sets"][s] = {"p_labels_mean": pab, "top1_label_rate": top,
                          "passed": pab >= float(g["p_labels_mean_min"]) and top >= float(g["top1_label_rate_min"])}
    out["passed"] = all(v["passed"] for v in out["sets"].values())
    return out


def gpu_peak_gib() -> float | None:
    import torch
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if torch.cuda.is_available() else None


def empty_cache() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_peak() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def run(out: Path, device: str, status: Status, run_id: str) -> dict:
    import torch
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import adapter_for_config
    from aadistill.models.teacher import load_teacher
    from stages.depth_reasoning_importance import measure as MS
    d = design()
    manifest, items = check_data(d)
    status.mark("DATA_OK")
    t0 = time.time()
    model, tok, tident = load_teacher(d["teacher"]["model"], d["teacher"]["revision"], dtype=d["teacher"]["dtype"],
                                      device=device, attn_implementation=d["teacher"]["attention"])
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    register_builtin_adapters()          #: registration is explicit; nothing registers on import (attempt 1)
    adapter = adapter_for_config(model.config)
    if len(adapter.blocks(model)) != int(d["teacher"]["n_blocks"]):
        raise DriverError(f"the teacher has {len(adapter.blocks(model))} blocks, the design says "
                          f"{d['teacher']['n_blocks']}")
    checks = {"teacher_identity": tident, "teacher_load_seconds": round(time.time() - t0, 1),
              "tokenizer": check_tokenizer(tok, items), "materialization": check_materialization(d, manifest, items)}
    status.mark("TEACHER_OK")
    labels = manifest["prompt_protocol"]["label_token_ids"]
    label_ids = (int(labels["A"]), int(labels["B"]))
    passes = {k: MS.build_rows(k, v, items, device) for k, v in manifest["materialization"]["passes"].items()}
    ident = identity(d)
    done = done_units(out, ident)
    names = unit_names(d)
    summary = {"run_id": run_id, "identity": ident, "checks": checks, "units": {}, "resumed": sorted(done)}

    def write(unit: str, body: dict, started: float) -> None:
        rec = {"schema": SCHEMA, "unit": unit, "run_id": run_id, "identity": ident, "complete": True,
               "seconds": round(time.time() - started, 2), "gpu_peak_gib": gpu_peak_gib(), "finished_utc": utc(),
               **body}
        write_json(units_dir(out) / f"{unit}.json", rec)
        summary["units"][unit] = {"seconds": rec["seconds"], "gpu_peak_gib": rec["gpu_peak_gib"]}
        status.mark(f"UNIT:{unit}")

    # -- the teacher (always run: its log-probabilities feed the deletions' KL) --
    reset_peak()
    started = time.time()
    rows_out, lps, geo, row_seconds = [], {}, {}, {}
    for key, rows in passes.items():
        for row in rows:
            s0 = time.time()
            rec, lp, g = MS.teacher_row(adapter, model, row, label_ids)
            row_seconds[row.key] = round(time.time() - s0, 3)
            rows_out.append(rec)
            for j, item in enumerate(row.item_ids):
                lps[item] = lp[j]
            geo[row.key] = g
    teacher = MS.merge(rows_out)
    rep = {}
    for key, rows in passes.items():                       #: the first row of every pass, again
        again, _, _ = MS.teacher_row(adapter, model, rows[0], label_ids)
        rep[key] = max(abs(a - teacher[i]["margin"]) for a, i in zip(again["margin"], again["item_ids"]))
    first = passes["measurement|0"][0]
    own, via = MS.model_logits(model, first), MS.adapter_logits(adapter, model, first)
    teacher_checks = {"repeat_first_row_max_abs_margin_diff": rep,
                      "own_logits_vs_adapter_path_max_abs": float((own - via).abs().max())}
    if "teacher" in done:
        prev = done["teacher"]["items"]
        diff = max(abs(teacher[i]["margin"] - prev[i]["margin"]) for i in teacher)
        teacher_checks["resume_reproduces_recorded_margins_max_abs"] = diff
        summary["units"]["teacher"] = {"resumed": True, "max_abs_margin_diff_vs_recorded": diff}
        status.mark("UNIT:teacher(resumed)")
    else:
        write("teacher", {"items": teacher, "geometry_by_row": geo, "row_seconds": row_seconds,
                          "checks": teacher_checks}, started)
    gate = readout_gate(d, teacher, items, label_ids)
    summary["readout_gate"] = gate
    write_json(out / "records" / "readout_gate.json", gate)
    if not gate["passed"]:
        status.mark("READOUT_INVALID")
        raise DriverError(f"READOUT_INVALID: the teacher's readout fails the registered gate {gate['sets']}")
    status.mark("READOUT_OK")
    empty_cache()

    # -- the gradient sweeps --
    for s in SETS:
        unit = f"grad__{s}"
        if unit in done:
            continue
        reset_peak()
        started = time.time()
        parts, row_seconds, recomputed = [], {}, {}
        for key in (f"{s}|0", f"{s}|1"):
            for row in passes[key]:
                s0 = time.time()
                g = MS.grad_row(adapter, model, row)
                row_seconds[row.key] = {"seconds": round(time.time() - s0, 3), "decisions": len(row.cols),
                                        "tokens": int(row.input_ids.shape[1])}
                recomputed[row.key] = all(g["recompute_equal"].values())
                parts.append(g)
        rec = MS.merge(parts)
        vs_teacher = max(abs(rec[i]["margin"] - teacher[i]["margin"]) for i in rec)
        again = MS.grad_row(adapter, model, passes[f"{s}|0"][0])
        rep_diff = max(abs(a - b) for i, row_i in zip(again["item_ids"], again["importance"])
                       for a, b in zip(row_i, rec[i]["importance"]))
        write(unit, {"items": rec, "row_seconds": row_seconds,
                     "checks": {"margins_vs_teacher_max_abs": vs_teacher,
                                "first_row_again_max_abs_importance_diff": rep_diff,
                                "recompute_equal_by_row": recomputed}}, started)
        empty_cache()

    # -- the single-block deletions --
    for b in range(int(d["teacher"]["n_blocks"])):
        unit = f"delete__{b:02d}"
        if unit in done:
            continue
        reset_peak()
        started = time.time()
        parts, row_seconds = [], {}
        for key, rows in passes.items():
            for row in rows:
                s0 = time.time()
                tl = torch.stack([lps[i] for i in row.item_ids])
                parts.append(MS.deleted_row(adapter, model, b, row, label_ids, tl))
                row_seconds[row.key] = round(time.time() - s0, 3)
        body = {"items": MS.merge(parts), "row_seconds": row_seconds, "block": b}
        if b == 0:
            z = MS.scaled_zero_logits(adapter, model, 0, first)
            g = MS.deleted_logits(adapter, model, 0, first)
            body["checks"] = {"bypass_equals_scaled_alpha_zero": bool(torch.equal(z, g)),
                              "max_abs": float((z - g).abs().max())}
        write(unit, body, started)

    # -- the scaled updates (measurement set) --
    for eps in d["taylor_check"]["eps"]:
        for b in range(int(d["teacher"]["n_blocks"])):
            unit = f"scale__{b:02d}__{eps}"
            if unit in done:
                continue
            reset_peak()
            started = time.time()
            parts = [MS.scaled_row(adapter, model, b, 1.0 - float(eps), row)
                     for key in ("measurement|0", "measurement|1") for row in passes[key]]
            write(unit, {"items": MS.merge(parts), "block": b, "eps": float(eps)}, started)

    missing = [u for u in names if not (units_dir(out) / f"{u}.json").is_file()]
    summary.update(status="COMPLETE" if not missing else "INCOMPLETE", missing=missing,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    status = Status(Path(a.status))
    out = Path(a.out)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    try:
        restored = restore(Path(a.resume), out) if a.resume else []
        status.mark("P1_STARTED")
        rep = run(out, a.device, status, a.run_id)
        rep.update(schema="aadistill.stage1.depth_reasoning_importance.report/v1", restored=restored,
                   finished_utc=utc())
        write_json(out / "report.json", rep)               #: what the launcher's products check reads
        status.mark("ALL_DONE" if rep["status"] == "COMPLETE" else "RUN_FAILED")
        return 0 if rep["status"] == "COMPLETE" else 1
    except Exception as exc:  # noqa: BLE001
        write_json(out / "error.json", {"error": f"{type(exc).__name__}: {exc}",
                                        "traceback": traceback.format_exc()[-8000:], "utc": utc()})
        status.mark("RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
