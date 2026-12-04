"""Whether the residual arm's built initialization is an existing condition's, tensor for tensor -- in which case,
with the same protocol and seed, that condition's training and evaluation are reused and no training session runs.

* D: the same kept blocks and every tensor equal to D's init (`configs/stages/stage-1/depth_merge/
  depth_init_tensor_digests.json`, `frozen_mapping.tensor_sha256` of every tensor of D's init 76c8ca19...);
* a margin arm (depth_margin_selection): the same kept blocks and the same ``model.safetensors`` sha256 (the bytes
  of the one shard, so every tensor) as its COMPLETE init record.

Same kept blocks with an identity not proven equal is reported as such and decides nothing: the arm trains unless
the maintainer rules otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_residual_selection.common import REPO, design

D_DIGESTS = REPO / "configs/stages/stage-1/depth_merge/depth_init_tensor_digests.json"


def match(rec: dict) -> dict:
    """``{"reuse": condition or None, "checked": [...]}`` for the residual arm's init record ``rec``."""
    d = design()
    ck = rec["checkpoint"]
    kept = [int(k) for k in ck["kept"]]
    checked, reuse = [], None
    dk = [int(k) for k in d["arms"]["D"]["kept"]]
    if kept == dk:
        ref = json.loads(D_DIGESTS.read_text())
        mine = ck.get("tensor_sha256") or {}
        same = bool(mine) and mine == ref["tensors"]
        checked.append({"condition": "D", "kept_equal": True, "tensor_identical": same,
                        "basis": f"{D_DIGESTS.relative_to(REPO)} ({ref['n_tensors']} tensors)"})
        reuse = "D" if same else None
    else:
        checked.append({"condition": "D", "kept_equal": False})
    for arm in ("depth_margin_grad", "depth_margin_real"):
        p = REPO / d["arms"][arm]["init_record"]
        other = json.loads(p.read_text())
        ok_kept = [int(k) for k in other["checkpoint"]["kept"]] == kept
        row = {"condition": arm, "kept_equal": ok_kept}
        if ok_kept:
            same = other["checkpoint"]["files_sha256"]["model.safetensors"] == ck["files_sha256"]["model.safetensors"]
            row.update(tensor_identical=same, basis=f"{p.relative_to(REPO)} :: model.safetensors sha256")
            reuse = reuse or (arm if same else None)
        checked.append(row)
    unproven = [c["condition"] for c in checked if c["kept_equal"] and not c.get("tensor_identical")]
    return {"reuse": reuse, "checked": checked, "kept_equal_identity_unproven": unproven,
            "rule": "reuse only a tensor-identical init under the same protocol and seed; otherwise train"}


def write(rec_path: Path, out: Path) -> dict:
    doc = {"init_record": str(Path(rec_path).resolve().relative_to(REPO)), **match(json.loads(Path(rec_path).read_text()))}
    Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    return doc
