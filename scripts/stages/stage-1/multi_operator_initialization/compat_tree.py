#!/usr/bin/env python3
"""The robust recipe's training computation in this tree against the implementation its coefficient was MEASURED
under ($0, CPU): the term and the trainer (``module_output.py``, ``train.py``) of the measurement's session commit,
exported from git, beside this tree's -- each run in a process of its own on the same toy cases.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/compat_tree.py [--write]

* **What is compared.** Tiny students and a teacher through the REAL trainer of each tree, on three paths: the
  recurrent-depth student (a block executed at two logical layers) by logical position with an exclusion (an FFN term
  of the shared block's second call: the robust recipe), the same without an exclusion (the hybrid's round-1
  calibration), and a stock student by ``same_index`` (MOS's 3.8) -- each with and without gradient checkpointing, on micro-batches of different KD row counts: one optimizer
  step (every scalar it reports, every parameter after it) and the read-only objective gradient (its sums, every
  parameter gradient) -- by the sha256 of each tensor's bytes, exactly. This tree runs each case twice: as the
  measurement configured it, and with the no-gradient diagnostic of the excluded terms on
  (``loss.module_output.diagnose_excluded``), which may ADD readings (the diagnosed terms, ``module_diagnostic``) but
  must leave every number the measured implementation reports, and every gradient and parameter, unchanged.
* **What it is not.** A CPU equality on toy models (float32): it shows the code computes the same training step on the
  same inputs; it is not a CUDA claim.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.tree_compat/v1"
OUT = C.RESULTS / "moi_rmos_compat.json"
FILES = ("src/aadistill/training/module_output.py", "src/aadistill/training/train.py")
HELPERS = REPO / "tests" / "training"
#: the toy recurrent student's second logical layer is block 0's second call: excluding its FFN term exercises a
#: shared block whose other call stays supervised
EXCLUDED = {"ffn": [1]}
#: the robust recipe's path (recurrent, an exclusion), and the two paths the earlier frozen coefficients were measured
#: on -- the ordinary one (MOS's 3.8: a stock student, ``same_index``) and the recurrent one without an exclusion (the
#: hybrid's round-1 calibration) -- so a trainer change is certified wherever a sealed measurement is still read
CASES = tuple({"path": path, "mode": m, "gc": gc, "weight": 0.5, "points": ["attention", "ffn"], "excluded": ex}
              for path, ex in (("recurrent", EXCLUDED), ("recurrent", {}), ("ordinary", {}))
              for m in ("step", "gradient") for gc in (False, True))

PROBE = r'''
import hashlib, json, sys, tempfile
from pathlib import Path
src, helpers, out, cases = sys.argv[1:5]
sys.path[:0] = [src, helpers]
import torch
from aadistill.training import train as TR          #: first: the helpers put the checkout's src on the path
from aadistill.training import module_output as MO
import test_module_output as T
for m in (TR, MO, T.TR if hasattr(T, "TR") else TR):
    assert Path(m.__file__).resolve().is_relative_to(Path(src).resolve()), m.__file__

def h(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

res = []
for case in json.loads(cases):
    rec = case["path"] == "recurrent"
    spec = dict((T.logical_cfg if rec else T.module_cfg)(case["weight"], tuple(case["points"])))
    if case["excluded"]:
        spec["excluded_terms"] = case["excluded"]
    if case.get("diagnose"):
        spec["diagnose_excluded"] = True
    with tempfile.TemporaryDirectory() as tmp:
        tr = TR.Trainer(T.cfg(Path(tmp), module=spec, gradient_checkpointing=case["gc"]),
                        T.recurrent_student() if rec else T.student(), T.uneven_blocks(), teacher=T.teacher(),
                        device="cpu")
        if case["mode"] == "step":
            o = tr.step_once()
        else:
            acc = TR.objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False)
            o = {k: acc[k] for k in ("module", "module_total", "kd_total")}
            o["module_by_term"] = {f"{l}:{p}": v for (l, p), v in sorted(acc["module_by_term"].items())}
        grads = {n: h(p.grad) for n, p in tr.student.named_parameters() if p.grad is not None}
        params = {n: h(p) for n, p in tr.student.named_parameters()}
    res.append({"case": case, "out": json.loads(json.dumps(o, default=str)), "grads": grads, "params": params})
Path(out).write_text(json.dumps(res))
'''


def _probe(src: Path, cases, work: Path) -> list[dict]:
    work.mkdir(parents=True, exist_ok=True)
    script, out = work / "probe.py", work / "out.json"
    script.write_text(PROBE)
    r = subprocess.run([sys.executable, "-I", str(script), str(src), str(HELPERS), str(out), json.dumps(list(cases))],
                       capture_output=True, text=True, timeout=1800, cwd=str(work))
    if r.returncode != 0:
        raise C.MOIError(f"the probe under {src} failed: {r.stderr[-1500:]}")
    return json.loads(out.read_text())


def export(commit: str, dest: Path) -> Path:
    """``src/`` of ``commit``, exported from git into ``dest`` (the measured implementation, never the working tree)."""
    dest.mkdir(parents=True, exist_ok=True)
    tar = dest / "src.tar"
    with open(tar, "wb") as fh:
        subprocess.run(["git", "archive", commit, "src"], cwd=REPO, stdout=fh, check=True)
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")
    return dest / "src"


def _subset(base, cur) -> bool:
    """Every reading the measured implementation reports is the current one's, equal; the current may add readings
    (dict keys) beside them."""
    if isinstance(base, dict):
        return isinstance(cur, dict) and all(k in cur and _subset(v, cur[k]) for k, v in base.items())
    return base == cur


def compare(root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import robust_recipe as RR
    root = Path(root)
    commit = RR.MEASURED_COMMIT
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        base_src = export(commit, td / "base")
        base_sha = {f: C.sha256_file(td / "base" / f) for f in FILES}
        a = _probe(base_src, CASES, td / "run_base")
        b = _probe(root / "src", CASES, td / "run_off")
        c = _probe(root / "src", tuple({**x, "diagnose": bool(x["excluded"])} for x in CASES), td / "run_diag")
    rows = []
    for x, y, z in zip(a, b, c):
        rows.append({"case": x["case"],
                     "off": {"outputs_equal": x["out"] == y["out"], "gradients_equal": x["grads"] == y["grads"],
                             "parameters_equal": x["params"] == y["params"]},
                     "diagnose": {"base_readings_unchanged": _subset(x["out"], z["out"]),
                                  "gradients_equal": x["grads"] == z["grads"],
                                  "parameters_equal": x["params"] == z["params"],
                                  "readings_added": sorted(set(z["out"]) - set(x["out"]))},
                     "tensors_compared": len(x["grads"])})
    ok = all(all(r["off"].values()) and r["diagnose"]["base_readings_unchanged"] and r["diagnose"]["gradients_equal"]
             and r["diagnose"]["parameters_equal"] and r["tensors_compared"] > 0 for r in rows)
    measured = C.read_json(RR.run_dir(root) / "evidence" / "report.json")["identity"]["implementation"]["files_sha256"]
    return {"schema": SCHEMA, "status": "EQUAL" if ok else "DIFFERENT",
            "base": {"commit": commit, "files_sha256": base_sha,
                     "is_the_measured_identity": all(base_sha[f] == measured.get(f) for f in FILES),
                     "bound_by": f"{RR.MEASURED_RUN} (its report's implementation identity)"},
            "current": {"files_sha256": {f: C.sha256_file(root / f) for f in FILES}},
            "differing_files": sorted(f for f in FILES if base_sha[f] != C.sha256_file(root / f)),
            "cases": rows,
            "reading": ("this tree's term and trainer compute the measured implementation's training step and gradient "
                        "bit for bit on these inputs, with the diagnostic off and on (on, it only adds readings)"
                        if ok else "the implementations differ: the measured coefficient does not stand for this tree"),
            "scope": "CPU, float32, a tiny recurrent-depth student through each tree's real trainer; not a CUDA claim"}


def certifies(f: str, base_sha: str | None, current_sha: str | None, root: Path = C.REPO) -> bool:
    """Whether the committed record certifies ``f`` changed from ``base_sha`` to ``current_sha`` (the file's bytes now)
    -- what `compat` and `calibration.identity_matches` ask for a trainer file a sealed identity names."""
    p = Path(root) / C.rel(OUT)
    rec = C.read_json(p) if p.is_file() else {}
    return (rec.get("status") == "EQUAL" and (rec.get("base") or {}).get("is_the_measured_identity") is True
            and f in FILES and (rec.get("base") or {}).get("files_sha256", {}).get(f) == base_sha
            and (rec.get("current") or {}).get("files_sha256", {}).get(f) == current_sha
            and C.sha256_file(Path(root) / f) == current_sha)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = compare()
    if doc["status"] == "EQUAL" and not doc["base"]["is_the_measured_identity"]:
        doc["status"] = "DIFFERENT"
        doc["reading"] = "the exported base is not the measured implementation"
    if a.write:
        C.write_json(C.REPO / C.rel(OUT), doc)
    print(C.dumps({k: doc[k] for k in ("status", "differing_files", "base", "current")}))
    return 0 if doc["status"] == "EQUAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
