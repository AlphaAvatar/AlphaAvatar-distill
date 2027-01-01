#!/usr/bin/env python3
"""MOI round 2's slicing checked on the REAL bytes at $0 (dev box, CPU): the calibration session's own slicing and gate
functions (`r2_prep_driver.slice_tensors`, `compare`, `start_blocks_vs_teacher`) run on tensors read by HTTP range
requests from the registered start on the relay and from the pinned teacher on the hub -- for a few blocks, never the
whole model, nothing saved but the record.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_bytes.py [--blocks 0,17,35] [--write]

Before any tensor is read, each object's LFS sha256 (the hub's own record of the bytes it serves) is checked against
the registered start's ``model.safetensors`` and the design's pinned teacher shards. For every candidate and every
chosen source block: (a) the start sliced by the candidate's START-coordinate selection equals the teacher sliced by its
TEACHER-coordinate selection, tensor by tensor, bit for bit (q_proj rows / o_proj columns of its heads, K/V, q/k and
block norms, FFN rows and columns of its neurons) and the outside tensors (embedding, final norm) equal; (b) the start's
block equals the teacher sliced at the start's own selection. D24's renumbering (new block j from source block r) is
the driver's. This is an ENTRY check of the slicing logic and coordinates on real bytes; the pod's gates still run on
every block of every candidate (`r2_prep_driver.gates`) and are what an init record requires.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import rounds as R  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_slice_check/v1"
RESULT = C.RESULTS / "moi_round2_slice_check.json"


def result_path(rnd: R.Round = R.ROUND2) -> Path:
    return C.RESULTS / f"moi_round{rnd.n}_slice_check.json"
DTYPES = {"BF16": "bfloat16", "F32": "float32", "F16": "float16"}


class Remote:
    """One safetensors object read by range requests: its header once, each tensor on demand (cached)."""

    def __init__(self, repo: str, path: str, revision: str | None = None):
        from huggingface_hub import get_session, hf_hub_url
        from huggingface_hub.utils import build_hf_headers
        self.url = hf_hub_url(repo, path, revision=revision)
        self.headers, self.session = build_hf_headers(), get_session()
        n = struct.unpack("<Q", self._range(0, 8))[0]
        self.header = json.loads(self._range(8, 8 + n))
        self.base = 8 + n
        self.cache: dict = {}
        self.bytes_read = 8 + n

    def _range(self, a: int, b: int) -> bytes:
        r = self.session.get(self.url, headers={**self.headers, "Range": f"bytes={a}-{b - 1}"}, follow_redirects=True,
                             timeout=600)
        r.raise_for_status()
        if len(r.content) != b - a:
            raise C.MOIError(f"{self.url}: {len(r.content)} bytes for a range of {b - a}")
        return r.content

    def names(self) -> set[str]:
        return {k for k in self.header if k != "__metadata__"}

    def get(self, name: str):
        import torch
        if name not in self.cache:
            e = self.header[name]
            a, b = e["data_offsets"]
            buf = bytearray(self._range(self.base + a, self.base + b))
            self.bytes_read += b - a
            self.cache[name] = torch.frombuffer(buf, dtype=getattr(torch, DTYPES[e["dtype"]])).reshape(e["shape"])
        return self.cache[name]


def lfs_sha256(repo: str, paths: list[str], revision: str | None = None) -> dict[str, str | None]:
    from huggingface_hub import HfApi
    info = {i.path: i for i in HfApi().get_paths_info(repo, paths, revision=revision, repo_type="model")}
    return {p: (getattr(info.get(p), "lfs", None).sha256 if getattr(info.get(p), "lfs", None) else None) for p in paths}


def check(blocks: list[int], root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_structure as R2S
    r2 = R2S.round2(root, rnd)
    s = r2["start"]
    srec = C.read_json(Path(root) / s["init_record"])["relay"]["init"]
    spath = f"{srec['prefix']}/init/model.safetensors"
    names = R2.arm_names(root, rnd)
    d0 = C.read_json(Path(root) / C.rel(R2.design_path(names[0])))
    t = d0["teacher"]
    pinned = C.read_json(Path(root) / C.rel(R2.expected_plan_path(names[0])))["units"][0]["config"][
        "lineage"]["teacher"]["weights_sha256"]
    got_s = lfs_sha256(srec["relay"], [spath])[spath]
    got_t = lfs_sha256(t["model"], sorted(pinned), revision=t["revision"])
    ident = {"start": {"path": spath, "lfs_sha256": got_s, "registered": s["model_safetensors_sha256"],
                       "equal": got_s == s["model_safetensors_sha256"]},
             "teacher": {"revision": t["revision"], "lfs_sha256": got_t, "pinned": pinned, "equal": got_t == pinned}}
    if not ident["start"]["equal"] or not ident["teacher"]["equal"]:
        raise C.MOIError(f"the hub's objects are not the registered bytes: {ident}")
    start = Remote(srec["relay"], spath)
    from huggingface_hub import get_session, hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    idx = get_session().get(hf_hub_url(t["model"], "model.safetensors.index.json", revision=t["revision"]),
                            headers=build_hf_headers(), follow_redirects=True, timeout=120).json()["weight_map"]
    shards: dict = {}

    def get_teacher(name):
        f = idx[name]
        if f not in shards:
            shards[f] = Remote(t["model"], f, revision=t["revision"])
        return shards[f].get(name)
    out = {"schema": SCHEMA, **({} if rnd.n == 2 else {"round": rnd.n, "start_arm": s["arm"]}),
           "computed_utc": C.utc(), "blocks": blocks, "objects": ident,
           "start_tensors": len(start.names()), "arms": {}}
    for arm in names:
        plan = D.slice_plan(arm, root)
        sub = {**plan, "blocks": [[j, r] for j, r in plan["blocks"] if r in blocks]}
        built = D.slice_tensors(start.get, sub, "start")
        teacher = D.slice_tensors(get_teacher, sub, "teacher")
        a = R2.arm_entry(arm, root)
        g = a["geometry"]
        hd, q, f, h = int(g["head_dim"]), int(g["num_attention_heads"]), int(g["intermediate_size"]), int(g["hidden_size"])
        want_shape = {"self_attn.q_proj.weight": [q * hd, h], "self_attn.o_proj.weight": [h, q * hd],
                      "mlp.gate_proj.weight": [f, h], "mlp.up_proj.weight": [f, h], "mlp.down_proj.weight": [h, f]}
        shapes = [k for k, v in built.items() for suffix, s_ in want_shape.items() if k.endswith(suffix)
                  and list(v.shape) != s_]
        out["arms"][arm] = {
            "blocks_checked": sub["blocks"],
            "built_equals_teacher_slices": D.compare(built, teacher, lambda k: True),
            "start_equals_teacher_slices": D.start_blocks_vs_teacher(start.get, get_teacher, sub),
            "shapes_are_the_structure": not shapes, "shape_mismatch": shapes[:6]}
        del built, teacher
    out["bytes_read"] = {"start": start.bytes_read, "teacher": sum(x.bytes_read for x in shards.values())}
    out["all_equal"] = all(v["built_equals_teacher_slices"]["equal"] and v["start_equals_teacher_slices"]["equal"]
                           and v["shapes_are_the_structure"] for v in out["arms"].values())
    out["scope"] = ("an ENTRY check on the real bytes of the blocks listed (every candidate's slicing of them, D24's "
                    "renumbering included), the embedding and the final norm; not the pod's gates, which run on every "
                    "block and are what an init record requires")
    out["authorizes"] = "nothing"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blocks", default="0,17,35")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--round", type=int, default=2)
    a = ap.parse_args(argv)
    rnd = R.get(a.round)
    doc = check([int(x) for x in a.blocks.split(",") if x], rnd=rnd)
    if a.write:
        C.write_json(result_path(rnd), doc)
        print(f"wrote {C.rel(result_path(rnd))}")
    print(json.dumps({k: doc[k] for k in ("all_equal", "bytes_read", "blocks")}, indent=1))
    print(json.dumps({k: {x: (v[x]["equal"] if isinstance(v[x], dict) else v[x]) for x in
                          ("built_equals_teacher_slices", "start_equals_teacher_slices", "shapes_are_the_structure")}
                      for k, v in doc["arms"].items()}, indent=1))
    return 0 if doc["all_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
