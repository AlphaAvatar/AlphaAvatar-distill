#!/usr/bin/env python3
"""The module-output term's new implementation against the SEALED one on the ordinary (non-recurrent) path ($0, CPU):
what the second seed of Q24 + MOS runs is the registered loss and reduction, while its implementation identity
honestly differs from seed 1's.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/compat.py [--write]

* **The two implementations.** The sealed ``src/aadistill/training/module_output.py`` is read from git at the commit
  this round started from (its sha256 is the one MOS's diagnostic, its frozen coefficient and seed 1's training bind:
  ``a2f93d21...``) and loaded as a module of its own; the current file is the one the tree holds. Nothing is
  re-stamped: the record names both sha256 and says which source files differ (``module_output.py`` only, of the four
  MOS's coefficient record binds).
* **What is compared.** Tiny stock Qwen3 student and teacher on CPU (another FFN width and query-head count than the
  teacher's, as Q24's), through the REAL trainer with the term at ``layers: "same_index"``: one training step and the
  read-only objective gradient, each with and without gradient checkpointing, both points and each point alone, on
  micro-batches with very different KD row counts -- every scalar the step reports and every parameter gradient,
  exactly (``==`` and ``torch.equal``), and the term's resolved layout and identity records (only the source sha256
  may differ).
* **What it is not.** A CPU equality on toy models: it shows the code computes the same numbers on the same inputs; it
  is not a CUDA claim, and the seed-2 session's own numbers are its own (another seed, another pod).
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "tests/training"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.mos_compat/v1"
OUT = C.RESULTS / "moi_mos_compat.json"
MODULE = "src/aadistill/training/module_output.py"
#: the four files MOS's frozen coefficient binds through its diagnostic's identity (`module_output_supervision.driver`)
BOUND = ("src/aadistill/training/module_output.py", "src/aadistill/training/hidden_state.py",
         "src/aadistill/training/train.py", "scripts/stages/stage-1/module_output_supervision/driver.py")
#: the commit this round's preparation started from (MOS closed out; nothing of the term changed since seed 1)
BASE_COMMIT = "56d1dcf7a6adec41bea6776564e42805161f523a"


def sealed_identity(root: Path = REPO) -> dict:
    """The implementation identity MOS's sealed diagnostic recorded (its report on the dev box), file by file."""
    rep = Path(C.read_json(Path(root) / C.rel(C.CONFIGS.parent / "module_output_supervision/coefficient.json"))
               ["diagnostic"]["store"]) / "module_output_supervision/report.json"
    return C.read_json(rep)["identity"]["implementation"]["files_sha256"]


def git_blob(commit: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=REPO, capture_output=True, check=True).stdout


def load_sealed(src: bytes, where: Path):
    """The sealed source as the module ``aadistill.training._module_output_sealed`` (its relative imports resolve in
    the same package), its bytes written to ``where`` so that its own ``__file__`` -- which its identity hashes -- is
    the sealed file's bytes."""
    import aadistill.training as pkg
    name = "aadistill.training._module_output_sealed"
    where = Path(where)
    where.write_bytes(src)
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = pkg.__name__
    mod.__file__ = str(where)
    exec(compile(src, str(where), "exec"), mod.__dict__)    # noqa: S102 -- the repository's own git blob
    sys.modules[name] = mod
    return mod


def _run(mo, case: dict, tmp: Path, recurrent: bool = False) -> dict:
    """One case through the real trainer with ``mo`` as the trainer's term module (``recurrent``: the recurrent-depth
    student by logical position, as the hybrid is supervised)."""
    import torch
    import test_module_output as T
    from aadistill.training import train as TR
    keep = TR.MO
    TR.MO = mo
    make, spec = ((T.recurrent_student, T.logical_cfg) if recurrent else (T.student, T.module_cfg))
    try:
        tr = TR.Trainer(T.cfg(tmp, module=spec(case["weight"], case["points"]),
                              gradient_checkpointing=case["gc"]),
                        make(), T.uneven_blocks(), teacher=T.teacher(), device="cpu")
        lay = mo.resolve(spec(case["weight"], case["points"]), make(), T.teacher())
        if case["mode"] == "step":
            out = tr.step_once()
        else:
            acc = TR.objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False)
            out = {k: acc[k] for k in ("module", "module_total", "kd_total")}
            out["module_by_term"] = {f"{l}:{p}": v for (l, p), v in sorted(acc["module_by_term"].items())}
        grads = {n: p.grad.detach().clone() for n, p in tr.student.named_parameters() if p.grad is not None}
        ident = mo.implementation_identity(spec(case["weight"], case["points"]), lay)
        objective = mo.objective_identity(spec(case["weight"], case["points"]), lay)
        return {"out": out, "grads": grads, "identity": ident, "objective": objective,
                "layout": {"layers": list(lay.layers), "terms": [list(t) for t in lay.terms],
                           "weights": dict(lay.weights)}}
    finally:
        TR.MO = keep
        del torch


CASES = ({"mode": "step", "gc": False, "weight": 0.5, "points": ("attention", "ffn")},
         {"mode": "step", "gc": True, "weight": 0.5, "points": ("attention", "ffn")},
         {"mode": "gradient", "gc": False, "weight": 1.0, "points": ("attention", "ffn")},
         {"mode": "gradient", "gc": True, "weight": 1.0, "points": ("attention", "ffn")},
         {"mode": "gradient", "gc": False, "weight": 1.0, "points": ("attention",)},
         {"mode": "gradient", "gc": False, "weight": 1.0, "points": ("ffn",)})


def compare(root: Path = REPO, tmp: Path | None = None) -> dict:
    import tempfile
    import torch
    from aadistill.training import module_output as NEW
    sealed_files = sealed_identity(root)
    blob = git_blob(BASE_COMMIT, MODULE)
    sha_blob = __import__("hashlib").sha256(blob).hexdigest()
    if sha_blob != sealed_files[MODULE]:
        raise C.MOIError(f"{MODULE} at {BASE_COMMIT[:8]} is {sha_blob[:12]}, the sealed diagnostic's "
                         f"{sealed_files[MODULE][:12]}")
    rows = []
    with tempfile.TemporaryDirectory() as td:
        base = Path(tmp or td)
        base.mkdir(parents=True, exist_ok=True)
        OLD = load_sealed(blob, base / "module_output_sealed.py")
        for i, case in enumerate(CASES):
            a = _run(OLD, case, base / f"old{i}")
            b = _run(NEW, case, base / f"new{i}")
            grads_equal = set(a["grads"]) == set(b["grads"]) and all(torch.equal(a["grads"][n], b["grads"][n])
                                                                    for n in a["grads"])
            id_diff = sorted(k for k in set(a["identity"]) | set(b["identity"])
                             if a["identity"].get(k) != b["identity"].get(k))
            rows.append({"case": {k: (list(v) if isinstance(v, tuple) else v) for k, v in case.items()},
                         "outputs_equal": a["out"] == b["out"], "gradients_equal": grads_equal,
                         "tensors_compared": len(a["grads"]), "layout_equal": a["layout"] == b["layout"],
                         "objective_identity_equal": a["objective"] == b["objective"],
                         "implementation_identity_differs_in": id_diff,
                         "module": a["out"].get("module")})
    from stages.multi_operator_initialization import compat_tree as CT
    now = {f: C.sha256_file(Path(root) / f) for f in BOUND}
    ok = all(r["outputs_equal"] and r["gradients_equal"] and r["layout_equal"] and r["objective_identity_equal"]
             and r["implementation_identity_differs_in"] == ["source_sha256"] for r in rows)
    #: this record swaps the TERM into the current trainer, so it certifies the term's file only; any other bound file
    #: that differs (the trainer, 2026-12-29: the excluded terms' diagnostic logs) must be certified by the cross-tree
    #: record at exactly the sealed and the current bytes, or this record is not EQUAL
    others = sorted(f for f in BOUND if f != MODULE and now[f] != sealed_files[f])
    elsewhere = {f: CT.certifies(f, sealed_files[f], now[f], root) for f in others}
    ok = ok and all(elsewhere.values())
    return {"schema": SCHEMA, "status": "EQUAL" if ok else "DIFFERENT",
            "sealed": {"commit": BASE_COMMIT, "files_sha256": sealed_files,
                       "bound_by": ["MOS's sealed diagnostic (mos_diag_20261226_102213) and its frozen coefficient 3.8",
                                    "seed 1's training session commit 4126edee (the same four files)"]},
            "current": {"files_sha256": now},
            "differing_files": sorted(f for f in BOUND if now[f] != sealed_files[f]),
            "certified": {MODULE: "this record (the sealed term swapped into this tree's trainer)",
                          **{f: (f"{C.rel(CT.OUT)} (cross-tree, EQUAL at these bytes)" if v else
                                 f"NOT certified: {C.rel(CT.OUT)} does not compare these bytes")
                             for f, v in elsewhere.items()}},
            "what_changed": ("module_output.py only: the new layer map 'logical_position' (a recurrent student "
                             "supervised per logical call), the student's adapter resolved through the family of its "
                             "blocks, one forward hook per distinct module whose k-th call is the k-th logical layer "
                             "executing it; and (2026-12-29) the optional key 'excluded_terms' (absent: every term "
                             "built, the same weights); under 'same_index' with a stock student and no key the same "
                             "modules, terms, weights, arithmetic and order"),
            "cases": rows,
            "reading": ("the ordinary path computes exactly what the sealed implementation computes on these inputs; "
                        "the seed-2 unit binds the CURRENT implementation (its resume identity's source sha256 is the "
                        "new file's), never re-labelled as the sealed one" if ok else
                        "the implementations differ on the ordinary path: the frozen 3.8 must not be carried over"),
            "scope": "CPU, float32, tiny Qwen3 models through the real trainer; not a CUDA claim"}


#: the commit whose module_output.py the hybrid's sealed calibration (moi_prep_20261228_110428) ran: a09214c4...
RECURRENT_BASE_COMMIT = "ea2728d3"
RECURRENT_OUT = C.RESULTS / "moi_robust_compat.json"


def compare_recurrent(root: Path = REPO) -> dict:
    """The current term against the one the hybrid's sealed calibration ran, on the RECURRENT path (a shared block
    supervised per logical call) without ``excluded_terms``: what Robust MOS Calibration reuses from that calibration
    (the full-MOS readings) is the current code's computation on the same inputs."""
    import hashlib
    import tempfile
    import torch
    from aadistill.training import module_output as NEW
    want = C.read_json(Path(root) / C.rel(C.RESULTS / "moi_calibration.json"))["identity"]["implementation"][
        "files_sha256"][MODULE]
    blob = git_blob(RECURRENT_BASE_COMMIT, MODULE)
    if hashlib.sha256(blob).hexdigest() != want:
        raise C.MOIError(f"{MODULE} at {RECURRENT_BASE_COMMIT} is not the hybrid calibration's {want[:12]}")
    rows = []
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        OLD = load_sealed(blob, base / "module_output_hybrid_sealed.py")
        for i, case in enumerate(CASES):
            a = _run(OLD, case, base / f"old{i}", recurrent=True)
            b = _run(NEW, case, base / f"new{i}", recurrent=True)
            grads_equal = set(a["grads"]) == set(b["grads"]) and all(torch.equal(a["grads"][n], b["grads"][n])
                                                                    for n in a["grads"])
            id_diff = sorted(k for k in set(a["identity"]) | set(b["identity"])
                             if a["identity"].get(k) != b["identity"].get(k))
            rows.append({"case": {k: (list(v) if isinstance(v, tuple) else v) for k, v in case.items()},
                         "outputs_equal": a["out"] == b["out"], "gradients_equal": grads_equal,
                         "tensors_compared": len(a["grads"]), "layout_equal": a["layout"] == b["layout"],
                         "objective_identity_equal": a["objective"] == b["objective"],
                         "implementation_identity_differs_in": id_diff})
    ok = all(r["outputs_equal"] and r["gradients_equal"] and r["layout_equal"] and r["objective_identity_equal"]
             and r["implementation_identity_differs_in"] == ["source_sha256"] for r in rows)
    return {"schema": SCHEMA, "status": "EQUAL" if ok else "DIFFERENT",
            "sealed": {"commit": RECURRENT_BASE_COMMIT, "module_output_sha256": want,
                       "bound_by": "the hybrid's sealed calibration moi_prep_20261228_110428 (results/moi_calibration.json)"},
            "current": {"module_output_sha256": C.sha256_file(Path(root) / MODULE)},
            "cases": rows,
            "reading": ("on the recurrent path without excluded_terms the current term computes exactly what the hybrid "
                        "calibration's computed on these inputs" if ok else
                        "the implementations differ on the recurrent path: the sealed full-MOS readings are not reused"),
            "scope": "CPU, float32, a tiny recurrent-depth student (block 0 at two logical layers) through the real "
                     "trainer; not a CUDA claim"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--recurrent", action="store_true",
                    help="the recurrent path against the hybrid calibration's term (results/moi_robust_compat.json)")
    a = ap.parse_args(argv)
    doc, out = (compare_recurrent(), RECURRENT_OUT) if a.recurrent else (compare(), OUT)
    if a.write:
        C.write_json(out, doc)
        print(f"wrote {C.rel(out)}: {doc['status']}")
    else:
        print(C.dumps(doc))
    return 0 if doc["status"] == "EQUAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
