#!/usr/bin/env python3
"""MOI's storage option A: four relay objects moved to the dev box, every weight byte kept, only their place changed
(maintainer brief 2026-12-28, the moi_train authorization). The verified relocation tool's own procedure
(`scripts/maintenance/consolidation/relocate_dms_option_a.py`: ``plan`` -> ``fetch`` -> ``retire``), each object with
THIS round's decision, record, tombstone prefix and reason written out -- never the tool's DMS defaults.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/relocate.py {plan | fetch | retire}

* ``plan`` ($0, read-only): the tool's dry run (sealed manifests, the relay's LFS sha256 of every path, the dev box's
  room) and this round's release check (`release_problems`).
* ``fetch``: each object downloaded in full, every file re-hashed on the dev box's disk, the safetensors header and a
  tensor read back, the structure checked against the object's expected parameter count, dtype and depth; its
  retention record moved to the dev box with the migration record written.
* ``retire`` (no pod on the account; after ``fetch``): before any byte goes, `release_problems` again on the live
  listing -- the object's LFS objects referenced by no path outside its prefix, its freed bytes its listed LFS
  bytes; then the tool's own order: the local copy re-hashed, the tombstone FIRST, the relay copy removed, confirmed
  absent, the local copy re-hashed once more.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

RECORD = "logs/stages/stage-1/multi_operator_initialization/storage/relocation_option_a.json"
DECISION = ("maintainer brief 2026-12-28 (UTC), the moi_train authorization: 「同意将以下四个对象经核验迁到开发机，保留全部"
            "模型权重字节，只改变存放位置：1. FAA Q8 final；2. FAA Q8 未训练初始化；3. FAA Q24 final；4. Q24＋MOS seed 1 "
            "final。执行顺序沿用已验证的迁移流程：下载完整文件 → 逐文件重新哈希及结构核验 → 更新留存位置并写迁移记录 → 写 "
            "tombstone → 删除对应 relay 副本 → 复查副本确实不存在和实际释放空间。」")
REASON = ("relocation to the dev box (MOI storage option A, maintainer brief 2026-12-28): the object is kept on the dev "
          "box, verified file by file and structurally, and registered; the relay copy is redundant and its room is the "
          "moi_train pair session's save-point rotation")
#: what each object must load as (FAA's structures.json; finals in float32, the untrained init in bfloat16)
EXPECTED = {"faa_q8_final": {"n_parameters": 2005270016, "dtype": "F32", "num_hidden_layers": 36},
            "faa_q8_init": {"n_parameters": 2005270016, "dtype": "BF16", "num_hidden_layers": 36},
            "faa_q24_final": {"n_parameters": 2028862976, "dtype": "F32", "num_hidden_layers": 36},
            "mos_s1_final": {"n_parameters": 2028862976, "dtype": "F32", "num_hidden_layers": 36}}


def tool():
    spec = importlib.util.spec_from_file_location(
        "relocate_dms_option_a", REPO / "scripts/maintenance/consolidation/relocate_dms_option_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def release_problems(name: str, tree: dict | None = None) -> list[str]:
    """The object's relay release as the live listing states it: its LFS objects referenced by no path outside its
    prefix, the bytes freed equal to its listed LFS bytes (`quote.release_of`, `relay.remove`'s rule)."""
    from stages.multi_operator_initialization import quote as Q
    tree = tree if tree is not None else Q.relay_tree()
    c = Q.RELAY_CANDIDATES[name]
    r = Q.release_of(tree, [c["prefix"]])
    bad = []
    if r["paths"] == 0:
        bad.append(f"{c['prefix']}: nothing listed on the relay")
    if r["shared_objects_kept"]:
        bad.append(f"{c['prefix']}: LFS objects shared with paths that stay: {r['shared_objects_kept']}")
    if r["freed_bytes"] != r["listed_bytes"] - r["non_lfs_bytes"]:
        bad.append(f"{c['prefix']}: frees {r['freed_bytes']} of its {r['listed_bytes'] - r['non_lfs_bytes']} LFS bytes")
    return bad


def objects() -> dict:
    """The four objects (`quote.RELAY_CANDIDATES`), each with this round's decision, record, tombstone prefix, reason,
    expected structure and release gate."""
    from stages.multi_operator_initialization import quote as Q
    out = {}
    for name, c in Q.RELAY_CANDIDATES.items():
        o = dict(c["object"])
        o.update(decision=DECISION, record=RECORD, reason=REASON, expected=EXPECTED[name],
                 tombstone_prefix=f"relay_moi_option_a_{name}",
                 retire_problems=(lambda n=name: release_problems(n)))
        out[name] = o
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "fetch", "retire"))
    a = ap.parse_args(argv)
    t, objs = tool(), objects()
    if a.cmd == "plan":
        from stages.multi_operator_initialization import quote as Q
        tree = Q.relay_tree()
        doc = t.plan({k: {**o, "retire_problems": None} for k, o in objs.items()})
        doc["release_problems"] = {k: release_problems(k, tree) for k in objs}
        print(C.dumps(doc))
        return 0 if all(not v for v in doc["release_problems"].values()) and doc["fits"] else 1
    out = t.fetch(objs) if a.cmd == "fetch" else t.retire(objs)
    print(C.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
