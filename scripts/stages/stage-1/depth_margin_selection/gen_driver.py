#!/usr/bin/env python3
"""On-pod driver of the generation session (``dms_generate``): the frozen requests, sealed shard by shard, resumable.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1 /opt/train/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/gen_driver.py --run-id <id> --out <evidence> --work <dir> \\
        --status <file> --device cuda [--resume <earlier attempt's secured evidence archive>]

1. The request file (staged with the session, `generation.REQUESTS_DIR`) must hash to the round's manifest sha256
   (`generation.MANIFEST`); the teacher snapshot must be the design's (`teacher.check`, every shard and file).
2. Done requests: every shard an earlier attempt sealed (``--resume``: copied in, never over a file) or this one
   sealed, each verified against its ``.done`` marker (sha256, request-file sha256, its request ids); a request
   sealed twice with different outputs is refused. Only the remaining requests are generated.
3. A vLLM worker (``/opt/vllm/bin/python``, this file's ``worker`` mode) generates the remaining requests token in,
   token out, at each request's own seed (`generation.seed_of`: a resumed request draws the same sample), in chunks;
   each chunk is sealed the moment it finishes (``shards/shard_<attempt>_<NNNN>.jsonl`` written atomically, then its
   ``.done``). The dev box's poll secures every sealed shard as it appears.
4. ``report.json`` (COMPLETE only when every request of the file is sealed) and ``MARKER:ALL_DONE``.

Every verdict is reached on the dev box (`freeze`), never here.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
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

SCHEMA = "aadistill.stage1.depth_margin_selection.generation_shard/v1"
VLLM_PYTHON = "/opt/vllm/bin/python"
CHUNK = 256


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def write_atomic(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, p)


class Status:
    def __init__(self, path: Path):
        self.path = Path(path)

    def mark(self, m: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)


def seal(shards: Path, name: str, records: list[dict], requests_sha256: str) -> None:
    """One immutable shard and its marker (the marker last: a shard without one is not sealed)."""
    body = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in records).encode()
    write_atomic(shards / f"{name}.jsonl", body)
    write_atomic(shards / f"{name}.done", json.dumps({
        "schema": SCHEMA, "shard_sha256": sha(body), "requests_sha256": requests_sha256, "n": len(records),
        "request_ids": [r["request_id"] for r in records], "utc": utc()}, indent=1).encode())


def sealed(shards: Path, requests_sha256: str) -> dict[str, dict]:
    """request_id -> its sealed output, from every shard whose marker verifies (another request file's shards are
    ignored; a request sealed twice with different outputs is a defect)."""
    out: dict[str, dict] = {}
    for done in sorted(Path(shards).glob("*.done")):
        m = json.loads(done.read_text())
        f = done.with_suffix(".jsonl")
        if m.get("schema") != SCHEMA or m.get("requests_sha256") != requests_sha256 or not f.is_file():
            continue
        b = f.read_bytes()
        if sha(b) != m["shard_sha256"]:
            raise RuntimeError(f"{f.name} does not hash to its marker")
        recs = [json.loads(x) for x in b.decode().splitlines() if x]
        if [r["request_id"] for r in recs] != m["request_ids"]:
            raise RuntimeError(f"{f.name} holds other requests than its marker names")
        for r in recs:
            prev = out.get(r["request_id"])
            if prev is not None and prev["output_ids"] != r["output_ids"]:
                raise RuntimeError(f"request {r['request_id']} is sealed twice with different outputs")
            out[r["request_id"]] = r
    return out


def restore(src: Path, out: Path) -> list[str]:
    """An earlier attempt's sealed shards (a directory or its archive) into ``out/shards`` (never over a file)."""
    src = Path(src)
    if src.is_file():
        tmp = out.parent / "resume_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(tmp, filter="data")
        src = tmp
    got = []
    for p in sorted(src.rglob("shards/*")):
        if p.name.startswith(".") or not p.is_file():
            continue
        dest = out / "shards" / p.name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            got.append(p.name)
    return got


def worker(argv) -> int:                                         # pragma: no cover -- runs under /opt/vllm
    """vLLM, token in / token out, one sample per request at its own seed; a shard sealed per chunk."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--requests-sha256", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sampling", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--max-model-len", type=int, default=8192)
    a = ap.parse_args(argv)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    p = json.loads(a.sampling)
    reqs = [json.loads(x) for x in Path(a.requests).read_text().splitlines() if x]
    llm = LLM(model=a.model, dtype="bfloat16", seed=0, enable_prefix_caching=True, max_model_len=a.max_model_len)
    for k in range(0, len(reqs), a.chunk):
        chunk = reqs[k:k + a.chunk]
        sps = [SamplingParams(temperature=float(p["temperature"]), top_p=float(p["top_p"]),
                              top_k=int(p.get("top_k", -1) or -1), min_p=float(p.get("min_p", 0.0) or 0.0),
                              repetition_penalty=float(p.get("repetition_penalty", 1.0) or 1.0),
                              max_tokens=int(r["max_tokens"]), seed=int(r["seed"]), stop_token_ids=[151645],
                              skip_special_tokens=False) for r in chunk]
        outs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in chunk], sps, use_tqdm=False)
        recs = [{"request_id": r["request_id"], "output_ids": list(o.outputs[0].token_ids),
                 "finish_reason": o.outputs[0].finish_reason} for r, o in zip(chunk, outs)]
        seal(Path(a.shards), f"shard_{a.tag}_{k // a.chunk:04d}", recs, a.requests_sha256)
    return 0


def run(out: Path, work: Path, status: Status, run_id: str, manifest: Path | None = None) -> dict:
    """``manifest``: the request manifest whose current round this session generates (the kind's own, passed by its
    launcher: `generation.MANIFEST` for dms_generate, `generation.MANIFEST_V5` for dms_resample)."""
    from stages.depth_margin_selection import generation as G
    from stages.depth_margin_selection import teacher as T
    man = json.loads(Path(manifest or G.MANIFEST).read_text())
    rnd = man["rounds"][str(man["current_round"])]
    path = G.REPO / rnd["path"]
    reqs = G.read(path, rnd["sha256"])
    snap = T.snapshot()
    trec = T.check(snap)
    dec = G.decoder()
    shards = out / "shards"
    done = sealed(shards, rnd["sha256"])
    remaining = [r for r in reqs if r["request_id"] not in done]
    summary = {"run_id": run_id, "round": man["current_round"], "requests_sha256": rnd["sha256"],
               "n_requests": len(reqs), "sealed_before": len(done), "teacher": trec, "decoder": dec}
    status.mark("GENERATION_STARTED")
    if remaining:
        rf = work / "remaining.jsonl"
        rf.write_text("".join(json.dumps(r) + "\n" for r in remaining))
        t0 = time.time()
        cmd = [VLLM_PYTHON, str(Path(__file__).resolve()), "worker", "--requests", str(rf), "--requests-sha256",
               rnd["sha256"], "--model", str(snap), "--sampling", json.dumps(dec["sampling"]), "--shards", str(shards),
               "--tag", run_id.replace(".", "_")[-24:]]
        with (out / "worker.log").open("a") as log:
            rc = subprocess.run(cmd, cwd=G.REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        summary.update(worker_exit=rc, worker_seconds=round(time.time() - t0, 1))
    done = sealed(shards, rnd["sha256"])
    missing = [r["request_id"] for r in reqs if r["request_id"] not in done]
    summary.update(sealed=len(done), missing=len(missing), status="COMPLETE" if not missing else "INCOMPLETE",
                   generated_tokens=sum(len(x["output_ids"]) for x in done.values()))
    return summary


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "worker":
        return worker(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--manifest", default=None, help="repo-relative request manifest (default: generation.MANIFEST)")
    a = ap.parse_args(argv)
    status, out = Status(Path(a.status)), Path(a.out)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    try:
        restored = restore(Path(a.resume), out) if a.resume else []
        from stages.depth_margin_selection.common import REPO
        rep = run(out, Path(a.work), status, a.run_id, REPO / a.manifest if a.manifest else None)
        rep.update(schema="aadistill.stage1.depth_margin_selection.generation_report/v1", restored=restored,
                   finished_utc=utc())
        write_atomic(out / "report.json", json.dumps(rep, indent=1).encode())
        status.mark("ALL_DONE" if rep["status"] == "COMPLETE" else "RUN_FAILED")
        return 0 if rep["status"] == "COMPLETE" else 1
    except Exception as exc:  # noqa: BLE001
        write_atomic(out / "error.json", json.dumps({"error": f"{type(exc).__name__}: {exc}",
                                                     "traceback": traceback.format_exc()[-8000:],
                                                     "utc": utc()}).encode())
        status.mark("RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
