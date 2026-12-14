#!/usr/bin/env python3
"""The maintainer review's counterexamples (2026-12-15, P1-A1..A3, P1-B1..B5), each run on the SAME inputs against the
code at the review base (``7ce0b420``, read with ``git show`` and executed in its own namespace) and against this tree:
the before/after record the review asks for ($0, dev box, stand-ins for the GPU and the relay).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_review_counterexamples.py [--write]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

BASE = "7ce0b420"
OUT = REPO / "logs/stages/stage-1/depth_recurrence/results/fl_review_counterexamples.json"


def base_module(path: str, name: str):
    """The module at the review base, executed in a namespace of its own (this tree's imports otherwise)."""
    src = subprocess.run(["git", "show", f"{BASE}:{path}"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType(name)
    mod.__file__ = str(REPO / path)
    exec(compile(src, f"{BASE}:{path}", "exec"), mod.__dict__)
    return mod


# ---- P1-A1: the tensor check ---------------------------------------------------------------------------------------

def tiny(tmp: Path):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(5)
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, num_hidden_layers=6, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, tie_word_embeddings=True, max_position_embeddings=128)
    Qwen3ForCausalLM(cfg).save_pretrained(str(tmp / "teacher"))
    m = Qwen3ForCausalLM.from_pretrained(str(tmp / "teacher"), dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    m.config.use_cache = False
    return m


def edit(ck: Path, fn) -> None:
    from safetensors.torch import load_file, save_file
    sd = load_file(str(ck / "model.safetensors"))
    fn(sd)
    save_file(sd, str(ck / "model.safetensors"), metadata={"format": "pt"})


def p1_a1() -> dict:
    import torch
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import init_check as IC
    from stages.depth_margin_selection import inits as I
    old = base_module("scripts/stages/stage-1/depth_margin_selection/fl_driver.py", "base_fl_driver")
    register_builtin_adapters()
    ad = get_adapter("qwen3")
    kept = [0, 2, 5]
    cases = [("complete init", []),
             ("a block's mlp.down_proj.weight removed", ["layers.1.mlp.down_proj.weight"]),
             ("then norm.weight removed", ["layers.1.mlp.down_proj.weight", "norm.weight"]),
             ("then embed_tokens.weight removed", ["layers.1.mlp.down_proj.weight", "norm.weight", "embed_tokens.weight"])]
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        t = tiny(tmp)
        for name, drop in cases:
            ck = tmp / name.replace(" ", "_")
            I.build(ad, t, kept, ck, seed=1)
            edit(ck, lambda sd, drop=drop: [sd.pop(k) for k in drop])
            rows[name] = {"base 7ce0b420": "PASS" if old.tensor_check(ad, t, ck, kept)["ok"] else "FAIL",
                          "fixed": "PASS" if IC.tensor_check(ad, t, ck, kept)["ok"] else "FAIL"}
        _ = torch
    return rows


# ---- P1-A2 / A3: the order, and a check file reused without binding -----------------------------------------------

def p1_a2_a3() -> dict:
    import shutil
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import driver as DRV
    from stages.depth_margin_selection import fl_driver as FD
    from stages.depth_margin_selection import inits as I
    old = base_module("scripts/stages/stage-1/depth_margin_selection/fl_driver.py", "base_fl_driver2")
    register_builtin_adapters()
    ad = get_adapter("qwen3")
    kept = [0, 2, 5]
    calls = []
    saved = (I.put, I.hand_off, I.relay_holds)
    I.put = lambda rec, ck, w, r: (calls.append("put"), {"relay": "r", "prefix": "p", "verified": True,
                                                         "files_sha256": {f"init/{n}": x for n, x in
                                                                          rec["checkpoint"]["files_sha256"].items()}})[1]
    I.hand_off = lambda rec, w, r: (calls.append("handoff"), {"verified": True})[1]
    I.relay_holds = lambda rec, lister=None: None
    real_build = I.build

    def bad_build(adapter, model, kept_, ckpt, seed):
        real_build(adapter, model, kept_, ckpt, seed)
        edit(ckpt, lambda sd: sd.pop("norm.weight"))
    I.build = bad_build

    class St:
        def mark(self, m):
            calls.append(m)
    trec = {"root_teacher_id": "tiny", "root_teacher_sha256": "t" * 64}
    search = {"kept": kept, "identity_sha256": "s" * 64, "journal_sha256": "j" * 64}
    out = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            t = tiny(tmp)
            #: the base: init_for (put, handoff, COMPLETE) then the check
            o, w = tmp / "base/out", tmp / "base/work"
            calls.clear()
            st = DRV.init_for("depth_uniform_fl", search, o, w, t, ad, trec, "x", St())
            chk = old._check_for("depth_uniform_fl", st["status"], o, w, ad, t, kept, None, list(range(1, 20)), "cpu")
            out["P1-A2 a failing init"] = {"base 7ce0b420": {"record": st["status"], "uploaded_and_handed_off":
                                                            "put" in calls and "handoff" in calls,
                                                            "check": "PASS" if chk["tensors"]["ok"] else "FAIL"}}
            o2, w2 = tmp / "fix/out", tmp / "fix/work"
            calls.clear()
            try:
                FD.secure_init("depth_uniform_fl", search, o2, w2, t, ad, trec, "x", St(), ref_cfg=None,
                               ids=list(range(1, 20)), device="cpu")
                got = "COMPLETE"
            except Exception as exc:  # noqa: BLE001
                got = f"refused: {type(exc).__name__}"
            rec = json.loads((o2 / "inits/init_record_depth_uniform_fl.json").read_text())
            out["P1-A2 a failing init"]["fixed"] = {"record": rec["status"], "uploaded_and_handed_off":
                                                    "put" in calls or "handoff" in calls, "result": got}
            #: P1-A3: a check document of ANOTHER artifact beside a record whose files are gone
            I.build = real_build
            o3, w3 = tmp / "a3/out", tmp / "a3/work"
            FD.secure_init("depth_uniform_fl", search, o3, w3, t, ad, trec, "x", St(), ref_cfg=None,
                           ids=list(range(1, 20)), device="cpu")
            cp = o3 / "inits/checks_depth_uniform_fl.json"
            doc = json.loads(cp.read_text())
            doc["binding"]["weights_sha256"] = "0" * 64                   #: a check of other weights
            cp.write_text(json.dumps(doc))
            shutil.rmtree(w3)                                            #: a takeover on a new pod
            base_doc = old._check_for("depth_uniform_fl", "COMPLETE", o3, w3, ad, t, kept, None, [1, 2], "cpu")
            rec = json.loads((o3 / "inits/init_record_depth_uniform_fl.json").read_text())
            from stages.depth_margin_selection import init_check as IC
            out["P1-A3 a check of another artifact on a takeover"] = {
                "base 7ce0b420": "reused as is" if base_doc.get("binding", {}).get("weights_sha256") == "0" * 64
                else "re-checked",
                "fixed": "refused for its binding: " + "; ".join(IC.document_problems(doc, rec))[:160]}
    finally:
        I.put, I.hand_off, I.relay_holds = saved
        I.build = real_build
    return out


# ---- P1-B1: the barrier ----------------------------------------------------------------------------------------------

def p1_b1() -> dict:
    from shared.pod import parallel_units as PU
    old = base_module("scripts/shared/pod/parallel_units.py", "base_parallel_units")

    class C:
        def __init__(self, t=5000.0):
            self.t = t

        def __call__(self):
            return self.t

        def sleep(self, x):
            self.t += x

    def ready(root, p, e):
        Path(root, f"ready.{p}.json").write_text(json.dumps({"attempt": "A1", "party": p, "trains": True,
                                                            "ready_epoch": e, "ready_utc": "t", "ok": True,
                                                            "failed": [], "checks": {"x": {"ok": True}}}))
    cases = {"both READY, both alive": (1000.0, 1300.0, lambda p: True),
             "the first READY, then its process ended": (1000.0, 1001.0, lambda p: p != "a"),
             "the second READY, then its process ended": (1000.0, 1001.0, lambda p: p != "b"),
             "READY 2,701 s apart (bound 2,700 s)": (1000.0, 3701.0, lambda p: True),
             "READY exactly 2,700 s apart": (1000.0, 3700.0, lambda p: True)}
    rows = {}
    for name, (ea, eb, alive) in cases.items():
        r = {}
        for label in ("base 7ce0b420", "fixed"):
            with tempfile.TemporaryDirectory() as d:
                ready(d, "a", ea)
                ready(d, "b", eb)
                c = C()
                if label.startswith("base"):
                    got = old.Barrier(d, ("a", "b"), clock=c, sleep=c.sleep).coordinate(alive, timeout_s=2700)
                else:
                    got = PU.Barrier(d, ("a", "b"), attempt="A1", clock=c, sleep=c.sleep).coordinate(
                        alive, timeout_s=2700, first_ready_timeout_s=5400)
                r[label] = "RELEASE" if got["released"] else "ABORT"
        rows[name] = r
    return rows


# ---- P1-B2: four save points ------------------------------------------------------------------------------------------

def p1_b2() -> dict:
    """The review's sequence (A1, B1, A2 with A's handoff failing, B2) on the real mirror, the relay a double that keeps
    every object's bytes: the base mirror (its lock, no ledger) and this tree's (lock and ledger at 3 save points)."""
    import os
    from shared.pod import parallel_units as PU
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    sp = 1000
    res = {}
    for label in ("base 7ce0b420", "fixed"):
        mod = base_module("scripts/stages/stage-1/teacher_parent_initialization/train_driver.py", "base_tpi_td") \
            if label.startswith("base") else TD
        objects, peak, fail = {}, [0], set()

        def run_online(op, payload, timeout_s=0):
            if op == "put":
                sizes = {k: Path(v).stat().st_size for k, v in payload["files"].items()}
                objects[payload["prefix"]] = sum(sizes.values())
                peak[0] = max(peak[0], sum(objects.values()))
                return {"relay": "r", "prefix": payload["prefix"], "files_sha256": {k: "x" for k in sizes},
                        "bytes": sizes, "uploaded": sorted(sizes), "verified": True}
            if op == "remove":
                objects.pop(payload["record"]["prefix"], None)
                return {"verified_absent": True}
            raise ValueError(op)
        saved_r, saved_h = R.run_online, mod.handoff
        R.run_online = run_online
        mod.handoff = lambda rec, scratch, listing, msg, newest, d=None: {"verified": not any(u in listing for u in fail)}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            os.environ[PU.LOCK_ENV] = str(tmp / "relay.lock")
            if label == "fixed":
                led = PU.RelayLedger.create(tmp / "ledger.json", capacity_bytes=3 * sp,
                                            roots=[tmp / "out/a", tmp / "out/b"], register=True)
                os.environ[PU.LEDGER_ENV] = str(led.path)
            else:
                os.environ.pop(PU.LEDGER_ENV, None)
            ms = {}
            for arm in ("a", "b"):
                (tmp / "pod" / arm).mkdir(parents=True)
                (tmp / "out" / arm / f"u_{arm}").mkdir(parents=True)
                ms[arm] = mod.SavepointMirror(f"u_{arm}", tmp / "pod" / arm, tmp / "out" / arm / f"u_{arm}", 100,
                                              f"root/{arm}/u_{arm}", attempt="A1")

            def save(arm, step):
                ck = ms[arm].out_dir / "checkpoints" / f"step_{step:06d}" / "model"
                ck.mkdir(parents=True, exist_ok=True)
                (ck / "w.bin").write_bytes(b"\0" * sp)
                (ms[arm].out_dir / "checkpoints" / "latest.txt").write_text(f"step_{step:06d}")
                return ms[arm].mirror_once()
            trace = []
            save("a", 10)
            trace.append(sum(objects.values()) // sp)
            save("b", 10)
            trace.append(sum(objects.values()) // sp)
            fail.add("u_a")
            save("a", 20)
            trace.append(sum(objects.values()) // sp)
            got = save("b", 20)
            trace.append(sum(objects.values()) // sp)
            res[label] = {"save_points_after_each_step": trace, "peak_save_points": peak[0] // sp,
                          "b_second_upload": "deferred" if (got or {}).get("deferred") else "uploaded"}
            os.environ.pop(PU.LEDGER_ENV, None)
            os.environ.pop(PU.LOCK_ENV, None)
        R.run_online, mod.handoff = saved_r, saved_h
    return res


# ---- P1-B3: the pair's final under the rebuilt root -------------------------------------------------------------------

def p1_b3() -> dict:
    from stages.depth_merge import common as DC
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget import launch as SL
    old = base_module("scripts/stages/stage-1/single_operator_budget/launch.py", "base_sob_launch")
    arm = "depth_loop_ufl_mse"
    unit = f"{arm}-s20260726"
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fin = {"relay": "r", "prefix": f"p/{unit}/final/x", "files_sha256": {"model.safetensors": "f" * 64},
               "bytes": {"model.safetensors": 1}, "verified": True}
        for layout, root in (("the pair's own evidence (store/out/<arm>/<unit>)", tmp / "pair/store/out" / arm),
                             ("a single-arm session's (store/out/<unit>)", tmp / "single/store/out")):
            (root / unit).mkdir(parents=True)
            (root / unit / "final.json").write_text(json.dumps(fin))
            lfs = lambda paths: {q: "f" * 64 for q in paths}  # noqa: E731
            scr = root.parents[1] if "pair" in str(root) else root.parents[1]
            before = DC.bind_for(arm, L.VARIANT.kind_designs.get("v3_mse_fl_train"))
            try:
                b = old.retain("v3_mse_fl_train", "r", scr, arm=arm, record=tmp / f"b_{len(res)}.json", lfs_sha=lfs)
                f = SL.retain("v3_mse_fl_train", "r", scr, arm=arm, out=root, record=tmp / f"f_{len(res)}.json",
                              lfs_sha=lfs)
            finally:
                from stages.single_operator_budget import common as SC
                SC.restore(before)
            res[layout] = {"base 7ce0b420": b["status"], "fixed": f["status"]}
    return res


def run() -> dict:
    return {"schema": "aadistill.stage1.depth_recurrence.review_counterexamples/v1",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "base": BASE,
            "rule": "each counterexample on the same inputs, the base's code executed from git show, this tree's "
                    "imported; stand-ins for the GPU (a tiny Qwen3 on CPU) and the relay (a double keeping bytes)",
            "P1-A1 tensor check": p1_a1(), **p1_a2_a3(), "P1-B1 barrier": p1_b1(),
            "P1-B2 relay occupancy (save points of one size)": p1_b2(), "P1-B3 the pair's final at closeout": p1_b3(),
            "P1-B4, P1-B5": "the end-to-end rehearsal (results/pair_rehearsal.json) and the attempt terms of the "
                            "regenerated proposal (results/fl_quote.json) record them"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run()
    print(json.dumps(doc, indent=1, default=str))
    if a.write:
        OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
