#!/usr/bin/env python3
"""U-FL-Merge (V3-MSE-U-FL-Merge): U-FL's recurrent structure and V3-MSE-R's recovery, each shared block initialized
from the aligned equal-weight merge of its teacher span (maintainer brief 2026-12-17; prepared at $0, nothing granted).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/ufl_merge.py \\
        {check|spans|execution|design|diff|projected-plan|adopt|init-record|plan|quote|proposals} [--write] [--live]

One arm of variant DMR1-R (`depth_merge.common.ARMS`), ``depth_loop_ufl_merge_mse``, base ``UFLM``; two kinds
(`depth_recurrence.launch`): ``ufl_merge_build`` (the init, `ufl_merge_build.py`, its own grant) and
``ufl_merge_train`` (the recovery and eval-set-1 in both modes, its own grant). The direct comparator is U-FL
(``depth_loop_ufl_mse-s20260726``), whose sealed training and evaluation are reused.

**Everything U-FL is imported, never retyped** (``ufl_merge_design.json :: imports``, each record by sha256): the spans
come from U-FL's sealed recurrent init record (`spans`, checked against U-FL's derivation and the brief's table); the
starting point is U-FL's init, proved bit for bit against its sealed per-tensor digests (`ufl_digests`); the recurrent
config is U-FL's file; the training design is the FL design with only declared keys replaced (`design_doc`,
`design_diff`); the plan is `depth_merge.plan.derive`'s and may differ from U-FL's committed plan only in declared
leaves (`plan_diff`).

**The candidate** (`merged_block`, on the core's `layer_merge.merge_aligned_uniform`): for a span of several teacher
layers, each layer's RMSNorm gains folded into the linears that read them, each layer after the anchor permuted onto
the anchor by M-act's alignment, then every slot the plain mean, 1/|S| for every member; a span of one is U-FL's block
unchanged (`build_candidate` rewrites only the multi-member blocks). The alignment statistics are DMR1 V1's
statistics code on the same calibration, positions and session (`method_identity`); nothing reads eval-set-1.

Nothing in ``src/aadistill`` names this experiment, a layer, a span or a dollar amount (P3).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

ROUND = "U-FL-Merge"
LABEL = "V3-MSE-U-FL-Merge"
ARM = "depth_loop_ufl_merge_mse"
BASE = "UFLM"
METHOD = "M-align-eq"
BUILD_KIND = "ufl_merge_build"
TRAIN_KIND = "ufl_merge_train"
SEED = 20260726
UFL_ARM = "depth_loop_ufl_mse"
UFL_UNIT = f"{UFL_ARM}-s{SEED}"
#: this arm's training unit (`completion.unit_name`) and its evaluation sets' target (`completion.train_target`)
UNIT = f"{ARM}-s{SEED}"
TARGET = f"{ARM}_s{SEED}"
LOGS = REPO / "logs/stages/stage-1/depth_recurrence"
MERGE_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/ufl_merge_design.json"
DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/ufl_merge_training_design.json"
EXECUTION = REPO / "configs/stages/stage-1/depth_recurrence/execution_ufl_merge.json"
INITS = LOGS / "inits" / BASE
#: the build's COMPLETE init record, adopted from the build session's secured evidence (`adopt`)
MERGE_RECORD = INITS / "merge_record.json"
DESIGN_DIFF = LOGS / "results/ufl_merge_design_diff.json"
PLAN_DIFF = LOGS / "results/ufl_merge_plan_diff.json"
QUOTE = LOGS / "results/ufl_merge_quote.json"
PROPOSAL_BUILD = LOGS / "plans" / f"proposal_{BUILD_KIND}.json"
PROPOSAL_TRAIN = LOGS / "plans" / f"proposal_{TRAIN_KIND}.json"
#: the build's evidence directory inside a session's ``out`` and its init record there
OUT_DIR = "ufl_merge"
SCHEMA_MERGE = "aadistill.stage1.depth_recurrence.ufl_merge_init/v1"
STATS = "merge_statistics"
INIT_FILES = ("model.safetensors", "config.json")


class MergeError(RuntimeError):
    pass


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO.resolve()))


def dumps(doc) -> str:
    """Every record this module writes: strict JSON (no bare NaN or Infinity)."""
    return json.dumps(doc, indent=1, allow_nan=False, ensure_ascii=False) + "\n"


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---- the registered design and what it imports -------------------------------------------------------------------

def merge_design(root: Path = REPO) -> dict:
    return read_json(Path(root) / rel(MERGE_DESIGN))


def pin_problems(root: Path = REPO, d: dict | None = None) -> list[str]:
    """Every record the design imports hashes to the sha256 it pins (empty when all do)."""
    d = d or merge_design(root)
    bad = []
    for name, v in d["imports"].items():
        if not isinstance(v, dict):
            continue
        why = import_problem(name, v, root, d)
        if why:
            bad.append(why)
    rc = d["alignment"]["reuse_candidates"]
    for tag, v in rc.items():
        if isinstance(v, dict) and (not (Path(root) / v["path"]).is_file()
                                    or sha256_file(Path(root) / v["path"]) != v["sha256"]):
            bad.append(f"reuse candidate {tag}: {v['path']} is not the pinned record")
    return bad


#: the design's import that is a RETENTION record (where U-FL's final is kept): a verified relocation rewrites it, the
#: place changing and never the identity (AGENTS.md 2.5; maintainer brief 2026-12-19, FL-Next's relay room)
RETENTION_IMPORTS = ("ufl_finals",)


def import_problem(name: str, v: dict, root: Path = REPO, d: dict | None = None) -> str | None:
    """Why the import ``name`` (its pin ``v``) does not hold (None when it does): its pinned bytes, or -- the retention
    import only -- bytes reached from them by verified relocation steps of the SAME final, U-FL's sealed final
    (the FL session's committed ``final.json``, the pinned result's final; `artifact_location.pinned_record_holds`)."""
    p = Path(root) / v["path"]
    if not p.is_file():
        return f"{name}: {v['path']} is not here"
    if sha256_file(p) == v["sha256"]:
        return None
    if name not in RETENTION_IMPORTS:
        return f"{name}: {v['path']} is not the bytes the design pins ({v['sha256'][:12]})"
    from shared import artifact_location as AL
    fin = read_json(Path(root) / UFL_RUN / "evidence" / UFL_ARM / f"{UFL_ARM}-s{SEED}" / "final.json")
    if fin["files_sha256"].get("model.safetensors") != imported("fl_result", root, d)["units"]["UFL"]["final_sha256"]:
        return f"{name}: U-FL's sealed final is not the pinned result's final"
    got = AL.pinned_record_holds(root, v["path"], v["sha256"], f"{UFL_ARM}-s{SEED}/final", fin["files_sha256"],
                                 fin["prefix"])
    return None if got["holds"] else (f"{name}: {v['path']} is not the bytes the design pins ({v['sha256'][:12]}) and "
                                      f"no verified relocation of the same final leads to it: {got['why']}")


def imported(name: str, root: Path = REPO, d: dict | None = None) -> dict:
    d = d or merge_design(root)
    v = d["imports"][name]
    why = import_problem(name, v, root, d)
    if why:
        raise MergeError(why)
    return read_json(Path(root) / v["path"])


# ---- the mapping, from U-FL's sealed record ------------------------------------------------------------------------

def spans(root: Path = REPO, d: dict | None = None) -> list[tuple[int, ...]]:
    """U-FL's 16 spans from its sealed recurrent init record (``execution.spans``), refused unless they are U-FL's own
    derivation (`v3_mse_fl.schedule`: the uniform endpoint selection over the selection design's depth), the spans of
    their anchors (`layer_merge.spans_from_kept_blocks`), the brief's table (``mapping.expected``) and U-FL's
    schedule (each block once per teacher layer of its span)."""
    from aadistill.initialization.adapters.recurrent_depth import schedule_from_spans
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    from stages.depth_recurrence import v3_mse_fl as FL
    d = d or merge_design(root)
    rec = imported("ufl_init_record", root, d)
    got = [tuple(int(x) for x in s) for s in rec["execution"]["spans"]]
    exp = d["mapping"]["expected"]
    n_root = len(rec["execution"]["root_layer_of_layer"])
    anchors = [s[0] for s in got]
    bad = []
    if got != [tuple(s) for s in exp["spans"]] or anchors != list(exp["anchors"]):
        bad.append("U-FL's sealed spans are not the registered table")
    if spans_from_kept_blocks(n_root, anchors) != got:
        bad.append("U-FL's spans are not the spans of their anchors")
    sch = FL.schedule(UFL_ARM, root)
    if sch is None or [tuple(s) for s in sch["spans"]] != got or sch["kept_layers"] != anchors:
        bad.append("U-FL's sealed spans are not U-FL's derivation (v3_mse_fl.schedule)")
    s2 = schedule_from_spans(got)
    if (s2["layer_to_block"] != rec["execution"]["layer_to_block"]
            or s2["root_layer_of_layer"] != rec["execution"]["root_layer_of_layer"]
            or [len(s) for s in got] != rec["execution"]["executions_per_block"]
            or len(got) != int(exp["n_parameter_blocks"]) or n_root != int(exp["n_logical_layers"])):
        bad.append("U-FL's schedule is not its spans' (16 blocks, 36 logical layers, each block once per span layer)")
    if bad:
        raise MergeError("; ".join(bad))
    return got


def merged_spans(sp: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """The spans of several teacher layers: the blocks this round rewrites."""
    return [s for s in sp if len(s) > 1]


def pairs(sp: list[tuple[int, ...]]) -> list[tuple[int, int]]:
    """Every (anchor, member) of the multi-member spans: what the statistics and alignments are computed for."""
    return [(s[0], b) for s in merged_spans(sp) for b in s[1:]]


def block_of(sp: list[tuple[int, ...]]) -> dict[int, int]:
    """Teacher anchor -> its parameter block (U-FL's block j holds span j's anchor)."""
    return {s[0]: j for j, s in enumerate(sp)}


# ---- U-FL's init, as its sealed digests ------------------------------------------------------------------------------

def ufl_digests(root: Path = REPO, d: dict | None = None) -> dict[str, str]:
    """Every tensor of U-FL's init file by name -> sha256 of its raw bytes (`init_check.tensor_sha256`), from U-FL's
    sealed check, which bound them to U-FL's weights (``binding.weights_sha256``) and found every block's source by
    content."""
    d = d or merge_design(root)
    c = imported("ufl_init_checks", root, d)
    rec = imported("ufl_selection_init_record", root, d)
    if (c.get("ok") is not True or c["binding"]["weights_sha256"] != rec["checkpoint"]["files_sha256"]["model.safetensors"]
            or c["tensors"].get("ok") is not True):
        raise MergeError("U-FL's sealed check is not a passed check of U-FL's init")
    return dict(c["tensors"]["tensor_sha256"])


def ufl_init_files(root: Path = REPO, d: dict | None = None) -> dict[str, str]:
    """U-FL's init files by name -> sha256 (its selection init record)."""
    return dict(imported("ufl_selection_init_record", root, d)["checkpoint"]["files_sha256"])


def tensor_block(name: str) -> int | None:
    """The parameter block a tensor of the init file belongs to (``layers.<i>.``), else None."""
    parts = name.split(".")
    if "layers" in parts:
        i = parts.index("layers")
        if i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


# ---- the candidate ---------------------------------------------------------------------------------------------------

def alignments_of(stats: dict, span: tuple[int, ...]) -> list[dict | None]:
    """The span's alignments as `layer_merge.merge_aligned_uniform` reads them: None for the anchor, then each member's
    three permutations (``pair<a>_<b>.ffn_perm / kv_perm / q_perm_within``) -- and nothing else of the statistics."""
    from aadistill.initialization.planning.layer_merge import ALIGNMENT_KEYS
    out = [None]
    for b in span[1:]:
        key = f"pair{span[0]}_{b}"
        miss = [k for k in ALIGNMENT_KEYS if f"{key}.{k}" not in stats]
        if miss:
            raise MergeError(f"the statistics hold no {key}.{miss}")
        out.append({k: stats[f"{key}.{k}"] for k in ALIGNMENT_KEYS})
    return out


def merged_block(adapter, teacher, span: tuple[int, ...], stats: dict) -> tuple[dict, dict]:
    """The span's one block (role -> float64 tensor, on the host) and its record: the aligned equal-weight merge of
    every teacher layer of the span (`layer_merge.merge_aligned_uniform`), recomputed as the plain mean of the folded,
    permuted members and compared (`uniform` in the record: the largest difference, float64)."""
    import torch
    from aadistill.initialization.planning import layer_merge as LM
    n_q, n_kv, hd = adapter.head_groups(adapter.spec_of(teacher))
    blocks = adapter.blocks(teacher)
    members = [{k: v.cpu() for k, v in LM.block_tensors(adapter, blocks[b]).items()} for b in span]
    al = alignments_of(stats, span)
    out = LM.merge_aligned_uniform(adapter, members, al, n_q=n_q, n_kv=n_kv, head_dim=hd)
    #: an independent restatement of the rule: each member folded and permuted, then the arithmetic mean
    aligned = [LM.fold_norm_gains(adapter, members[0])] + [
        LM.permute_block(LM.fold_norm_gains(adapter, members[k]), ffn_perm=LM._ints(al[k]["ffn_perm"]),
                         kv_perm=LM._ints(al[k]["kv_perm"]), q_perm_within=LM._ints(al[k]["q_perm_within"]),
                         n_q=n_q, n_kv=n_kv, head_dim=hd) for k in range(1, len(span))]
    worst = max(float((out[r] - torch.stack([a[r] for a in aligned]).mean(0)).abs().max()) for r in out)
    if not worst <= 1e-12:
        raise MergeError(f"span {list(span)}: the merge is not the plain mean of its folded, aligned members ({worst})")
    return out, {"members": list(span), "reference": span[0], "folded": list(span), "permuted": list(span[1:]),
                 "weight_per_member": 1.0 / len(span), "slots": "every FFN neuron, query head, KV group and "
                 "block-level tensor at 1/|S|", "uniform": {"max_abs_difference_from_the_mean": worst}}


def state_digests(model) -> dict[str, str]:
    """The init file's tensors as `depth_margin_selection.inits.build` saves them (the inner model's state, names
    without its prefix) -> sha256 of the raw bytes (`init_check.tensor_sha256`)."""
    from stages.depth_margin_selection.init_check import tensor_sha256
    inner = getattr(model, "model", model)
    return {k: tensor_sha256(t) for k, t in inner.state_dict().items()}


def build_candidate(adapter, teacher, sp: list[tuple[int, ...]], stats: dict, digests: dict, *, seed: int):
    """U-FL's init rebuilt from the teacher (`frozen_mapping.keep_blocks` over the anchors) and proved to BE U-FL's init
    (every tensor's sha256 is U-FL's sealed one), then each multi-member span's block rewritten by `merged_block`;
    nothing else is written. Returns (the child, the record)."""
    from aadistill.initialization.planning import frozen_mapping as FM
    from aadistill.initialization.planning import layer_merge as LM
    child = FM.keep_blocks(adapter, teacher, [s[0] for s in sp], seed=seed)
    base = state_digests(child)
    differ = sorted(k for k in set(base) | set(digests) if base.get(k) != digests.get(k))
    if differ:
        raise MergeError(f"the child rebuilt from the teacher is not U-FL's init: {differ[:6]}")
    blocks = adapter.blocks(child)
    rec = {"base": {"tensors": len(base), "equal_to_ufl_init": len(base)}, "spans": {}}
    for j, s in enumerate(sp):
        if len(s) == 1:
            rec["spans"][str(list(s))] = {"block": j, "rule": "one member: U-FL's block unchanged"}
            continue
        tensors, how = merged_block(adapter, teacher, s, stats)
        LM.write_block(adapter, blocks[j], tensors)
        rec["spans"][str(list(s))] = {"block": j, **how}
    return child, rec


def state_check(model, sp: list[tuple[int, ...]], digests: dict) -> dict:
    """The candidate's tensors against U-FL's: outside the merged blocks every one equal, inside each merged block at
    least one different (`file_check` asks the same of the saved file)."""
    return _compare(state_digests(model), sp, digests)


def _compare(got: dict[str, str], sp: list[tuple[int, ...]], digests: dict) -> dict:
    merged = {j for j, s in enumerate(sp) if len(s) > 1}
    same_out, differ_out, per_block = 0, [], {}
    for name in sorted(set(got) | set(digests)):
        b = tensor_block(name)
        eq = got.get(name) is not None and got.get(name) == digests.get(name)
        if b in merged:
            pb = per_block.setdefault(str(b), {"equal": 0, "different": 0})
            pb["equal" if eq else "different"] += 1
        elif eq:
            same_out += 1
        else:
            differ_out.append(name)
    problems = ([f"outside the merged blocks, not U-FL's: {differ_out[:6]}"] if differ_out else []) + [
        f"merged block {b} is U-FL's in every tensor" for b, v in per_block.items() if v["different"] == 0]
    if set(got) != set(digests):
        problems.append(f"tensor names differ from U-FL's init: {sorted(set(got) ^ set(digests))[:6]}")
    return {"tensors": len(got), "outside_merged_equal_to_ufl": same_out, "outside_merged_different": differ_out,
            "merged_blocks": per_block, "problems": problems, "ok": not problems}


def file_check(ckpt: Path, sp: list[tuple[int, ...]], digests: dict, config_sha256: str) -> dict:
    """The saved init: one ``model.safetensors`` whose every tensor outside the merged blocks is U-FL's (sha256 of the
    raw bytes) and each merged block different; its ``config.json`` the very file U-FL's init has."""
    from safetensors import safe_open
    from stages.depth_margin_selection.init_check import tensor_sha256
    files = sorted(p.name for p in Path(ckpt).glob("*.safetensors"))
    got = {}
    with safe_open(str(Path(ckpt) / "model.safetensors"), framework="pt") as h:
        for k in h.keys():
            got[k] = tensor_sha256(h.get_tensor(k))
    out = _compare(got, sp, digests)
    out["shards"] = files
    out["config_sha256"] = sha256_file(Path(ckpt) / "config.json")
    out["config_is_ufl_s"] = out["config_sha256"] == config_sha256
    if files != ["model.safetensors"]:
        out["problems"].append(f"the init is not one model.safetensors shard: {files}")
    if not out["config_is_ufl_s"]:
        out["problems"].append("the init's config.json is not U-FL's file")
    out["ok"] = not out["problems"]
    return out


# ---- identities ------------------------------------------------------------------------------------------------------

def candidate_code() -> tuple:
    from aadistill.initialization.planning import layer_merge as LM
    return (LM.block_tensors, LM._params, LM.fold_norm_gains, LM.permute_block, LM.query_head_order, LM.head_rows,
            LM.MergeWeights, LM.merge_blocks, LM._ints, LM.merge_aligned_uniform, LM.write_block, alignments_of,
            merged_block, state_digests, build_candidate)


def method_identity() -> dict:
    """The code that computes each product, as code (`reasoning_inheritance.layer_merge.code_identity`: ast digests,
    docstrings and positions dropped): the statistics are DMR1 V1's statistics code (RI-LM1's collector and alignments,
    the core moments and assignment, depth_merge.merge's calibration and per-pair persistence); the candidate is the
    aligned equal-weight merge (`candidate_code`)."""
    from stages.depth_merge import merge as M
    LMX = M.lmx()
    return {"statistics": M.method_identity()["statistics"], "candidate": LMX.code_identity(*candidate_code())}


def identity(contract: dict, root: Path = REPO, d: dict | None = None) -> dict:
    """Each product's scientific identity from the contract and the design's facts (DMR1 V1's rule): the statistics'
    = teacher, mapping, calibration and statistics code; the checkpoint's adds the base (U-FL's init: its weights,
    config and per-tensor digests) and the merge (method, seed, candidate code)."""
    d = d or merge_design(root)
    t, st = d["teacher"], d["statistics"]
    ses = contract["session_contract"]
    sp = spans(root, d)
    parts = {
        "teacher": {k: t[k] for k in ("root_teacher_id", "root_teacher_sha256", "config_sha256", "num_parameters")},
        "mapping": {"spans": [list(s) for s in sp], "pairs": [list(p) for p in pairs(sp)],
                    "source": {k: d["imports"]["ufl_init_record"][k] for k in ("path", "sha256")}},
        "calibration": {"profile_id": st["profile_id"], "positions_of_operator": st["positions_of_operator"],
                        "expected": {k: st["expected"][k] for k in ("examples", "packed_sequences",
                                                                    "statistics_positions")},
                        "profiles": ses["session"]["profiles"], "session_config_hash": ses["session"]["config_hash"],
                        "measurement_protocol_id": ses["session"]["measurement_protocol_id"],
                        "forward_context": ses["session"]["forward_context"],
                        "operator_config_hashes": {h["step"]: h["derived"] for h in ses["config_hashes"]},
                        "execution": contract["execution"], "position_policy": contract["position_policy"]},
        "statistics_code": contract["method_identity"]["statistics"]["sha256"],
        "base": {"files_sha256": ufl_init_files(root, d), "tensor_digests_sha256": canonical_sha256(ufl_digests(root, d))},
        "merge": {"method": d["method"]["id"], "seed": int(d["build"]["init_seed"]),
                  "candidate_code": contract["method_identity"]["candidate"]["sha256"]}}
    stats = canonical_sha256({k: parts[k] for k in ("teacher", "mapping", "calibration", "statistics_code")})
    return {"parts": parts, "statistics": stats,
            "checkpoint": canonical_sha256({"statistics": stats, "base": parts["base"], "merge": parts["merge"]}),
            "rule": "sha256 of canonical JSON: statistics = teacher, mapping, calibration, statistics code; checkpoint "
                    "= the statistics' identity, the base (U-FL's init), the merge (method, seed, candidate code)"}


# ---- the build kind's hooks for the launcher ($0) -------------------------------------------------------------------

def build_conditions(root: Path = REPO) -> dict:
    """What a ufl_merge_build artifact binds by value (setup re-derives it from the pod's checkout): the merge design,
    every imported record and the candidate's and statistics' code identities."""
    d = merge_design(root)
    bad = pin_problems(root, d)
    if bad:
        from shared import study_engineering as SE
        raise SE.AuthorizationError("; ".join(bad))
    sp = spans(root, d)
    mi = method_identity()
    return {"merge_design_sha256": sha256_file(Path(root) / rel(MERGE_DESIGN)),
            "ufl_init_record_sha256": d["imports"]["ufl_init_record"]["sha256"],
            "ufl_init_checks_sha256": d["imports"]["ufl_init_checks"]["sha256"],
            "spans_sha256": canonical_sha256([list(s) for s in sp]),
            "statistics_code_sha256": mi["statistics"]["sha256"], "candidate_code_sha256": mi["candidate"]["sha256"]}


def out_record(out: Path) -> Path:
    return Path(out) / OUT_DIR / "init_record.json"


def merge_record_problems(rec: dict | None) -> list[str]:
    """Why a build's init record may not be trained from (empty when it may): COMPLETE, this arm's, its checks passed,
    the merge's code and method this tree's, its relay copy verified with the recorded hashes and handed off."""
    if not rec:
        return ["no init record"]
    bad = []
    if rec.get("schema") != SCHEMA_MERGE or rec.get("status") != "COMPLETE" or rec.get("arm") != ARM:
        bad.append(f"not a COMPLETE {ARM} merge init record ({rec.get('schema')}, {rec.get('status')})")
    ck = rec.get("checkpoint") or {}
    files = ck.get("files_sha256") or {}
    if set(files) != set(INIT_FILES):
        bad.append(f"the record's files are {sorted(files)}, not {list(INIT_FILES)}")
    checks = rec.get("checks") or {}
    for k in ("equivalence", "file", "reload", "recurrent"):
        if (checks.get(k) or {}).get("ok") is not True and (checks.get(k) or {}).get("passed") is not True:
            bad.append(f"check {k} not passed")
    if ((rec.get("identity") or {}).get("parts") or {}).get("merge", {}).get("method") != METHOD:
        bad.append("the record's method is not M-align-eq")
    r = (rec.get("relay") or {}).get("init") or {}
    if r.get("verified") is not True or r.get("files_sha256") != {f"init/{n}": x for n, x in files.items()}:
        bad.append("the init's relay copy is not verified with the recorded hashes")
    if (r.get("handoff") or {}).get("verified") is not True:
        bad.append("the init's relay handoff is not verified")
    rows = (rec.get("commit") or {}).get("selected_rows") or []
    if not any(x.get("single_shard_sha256") == files.get("model.safetensors") for x in rows):
        bad.append("the selected row is not the checkpoint")
    return bad


def build_completion(out: Path) -> dict:
    """What the build session's closeout asks of its secured evidence (empty when complete): the report COMPLETE and
    the init record trainable (`merge_record_problems`)."""
    bad = {}
    rep = Path(out) / "report.json"
    if not rep.is_file() or read_json(rep).get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    p = out_record(out)
    probs = merge_record_problems(read_json(p) if p.is_file() else None)
    if probs:
        bad["init"] = probs
    return bad


# ---- the execution settings (U-FL's entry, the arm renamed) -------------------------------------------------------

def execution_doc(root: Path = REPO) -> dict:
    """``execution_ufl_merge.json``: U-FL's entry of the FL execution file (`imports.ufl_execution`), its trainer
    environment, deviation and evidence unchanged, under this arm (a file of its own: the FL plans bind theirs by
    sha256)."""
    src = imported("ufl_execution", root)
    ent = copy.deepcopy(src["arms"][UFL_ARM])
    ent["evidence"]["ufl_run"] = ("v3_mse_fl_train_20261215_153450: U-FL's 9,701 steps under these settings without an "
                                  "out-of-memory error (runs/v3_mse_fl_train_20261215_153450/evidence)")
    return {"schema": src["schema"],
            "rule": (f"execution-only options of {LABEL} ({rel(DESIGN)} :: training.memory): U-FL's entry of "
                     f"{merge_design(root)['imports']['ufl_execution']['path']} unchanged, under this arm. plan.py "
                     "carries the arm's entry into its training plan (execution, with this file's sha256), so a "
                     "session's one-use authorization binds it; single_operator_budget.train_driver.train_unit sets "
                     "it for the trainer process only and restores it after; never in the unit's config or its hash."),
            "arms": {ARM: ent}}


def execution_problems(root: Path = REPO) -> list[str]:
    p = Path(root) / rel(EXECUTION)
    return [] if p.is_file() and p.read_text() == dumps(execution_doc(root)) else [f"{rel(EXECUTION)} is not the derivation"]


# ---- the training design (the FL design, the arm and its init replaced) -----------------------------------------

def merge_status(root: Path = REPO) -> dict:
    """The built init as the design records it: COMPLETE with its hashes once adopted, else PENDING."""
    p = Path(root) / rel(MERGE_RECORD)
    if not p.is_file():
        return {"status": f"PENDING: built by the {BUILD_KIND} session", "model_safetensors_sha256": None,
                "artifact_digest": None}
    rec = read_json(p)
    return {"status": rec.get("status"), "model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
            "artifact_digest": rec["checkpoint"]["artifact_digest"]}


def arm_entry(src_arm: dict, root: Path = REPO) -> dict:
    a = copy.deepcopy(src_arm)
    md = merge_design(root)
    m = merge_status(root)
    a.update({
        "label": (f"{LABEL}: U-FL's 16 blocks on 36 logical layers (U-FL's schedule), each multi-member span's block "
                  "initialized by the aligned equal-weight merge (M-align-eq) of its teacher layers, the two singleton "
                  "blocks U-FL's; V3-MSE-R's per-token normalized hidden-state term at weight 2.5 on every logical layer"),
        "base": BASE,
        "init": {"init_record": rel(INITS / "init_record.json"), "merge_record": rel(MERGE_RECORD),
                 "merge_design": {"path": rel(MERGE_DESIGN), "sha256": sha256_file(Path(root) / rel(MERGE_DESIGN))},
                 "method": md["method"]["id"], "build_kind": BUILD_KIND,
                 "model_safetensors_sha256": m["model_safetensors_sha256"], "artifact_digest": m["artifact_digest"],
                 "status": m["status"],
                 "rule": "built by the ufl_merge_build session from the teacher (ufl_merge_design.json :: method); "
                         "never U-FL's final, never another arm's init"}})
    return a


def design_doc(root: Path = REPO) -> dict:
    """The FL training design (`imports.fl_training_design`) with ONLY: schema, status, derived_from_fl, merge, arms,
    the training keys naming the arm (unit_order, plans, seed_decision), schedules (U-FL's alone), storage placement
    (one final, no parallel lock), comparator, analysis, execution (one arm), not_authorized and authorizes."""
    md = merge_design(root)
    src = imported("fl_training_design", root, md)
    out = copy.deepcopy(src)
    out["schema"] = "aadistill.stage1.depth_recurrence.ufl_merge_training_design/v1"
    out["status"] = ("PREPARED 2026-12-17 (UTC) at $0 (maintainer brief 2026-12-17): nothing granted, issued or run; "
                     f"the kind {TRAIN_KIND} awaits its own grant after the {BUILD_KIND} session has built the init")
    out["derived_from_fl"] = {"path": md["imports"]["fl_training_design"]["path"],
                              "sha256": md["imports"]["fl_training_design"]["sha256"],
                              "rule": "every key not replaced here is the FL design's, so U-FL's (design_diff lists "
                                      "each replaced key and why)"}
    out["merge"] = {"design": {"path": rel(MERGE_DESIGN), "sha256": sha256_file(Path(root) / rel(MERGE_DESIGN))},
                    "method": md["method"]["id"], "build_kind": BUILD_KIND}
    out["arms"] = {ARM: arm_entry(src["arms"][UFL_ARM], root)}
    tr = out["training"]
    tr["unit_order"] = {"arms": [ARM], "seeds": [SEED]}
    tr["plans"] = {ARM: f"{rel(LOGS)}/plans/training_plan_{ARM}.json (depth_merge/plan.py --arm {ARM} --init-record "
                        f"{rel(INITS / 'init_record.json')})"}
    tr["seed_decision"] = {**tr["seed_decision"], "arm": [ARM], "kind": TRAIN_KIND,
                           "decision": "maintainer brief 2026-12-17: one candidate, one seed (20260726); no second "
                                       "seed started automatically"}
    out["schedules"] = {"rule": src["schedules"]["rule"], "UFL": src["schedules"]["UFL"]}
    st = out["storage"]
    st["phase_2_finals"] = {"placement": {ARM: "relay"},
                            "_placement": "the final kept on the relay like U-FL's; U-FL's init and final, both FL "
                                          "inits, V3-MSE-R's final, R's init and finals are KEPT (protected, never "
                                          "deleted, moved or overwritten by this round)"}
    st.pop("parallel", None)
    ufl_run = "logs/stages/stage-1/depth_recurrence/runs/v3_mse_fl_train_20261215_153450"
    out["comparator"] = {
        "u_fl": {"unit": UFL_UNIT, "role": "the direct comparator",
                 "result": md["imports"]["fl_result"]["path"], "run": ufl_run,
                 "final": md["imports"]["ufl_finals"]["path"], "plan": md["imports"]["ufl_training_plan"]["path"],
                 "reuse": "sealed training and evaluation, never retrained or re-evaluated"},
        "v3_mse_r": {**src["comparator"]["v3_mse_r"], "role": "existing reference"},
        "r": {**src["comparator"]["r"], "role": "existing reference; the Stage 1 depth baseline"}}
    out["analysis"] = {
        "comparisons": [{"pair": [f"{ARM}-s{SEED}", UFL_UNIT], "modes": ["H-T", "H-N"],
                         "reads": "the merge initialization against U-FL's anchor copy, the structure, recipe and "
                                  "budget the same: two initialization methods as wholes (folding, alignment and "
                                  "averaging not separated)"}],
        "references": [f"{ARM}-s{SEED} beside V3-MSE-R and R (existing sealed evaluations, never re-run)"],
        "statistic": src["analysis"]["statistic"],
        "interval": "the per-item paired difference on the 570 static fluid-reasoning items with the registered "
                    "item-group bootstrap: it describes item sampling at the two FIXED checkpoints only, not "
                    "training randomness",
        "set": "eval-set-1 is development-exposed: not a new blind test",
        "beside": src["analysis"]["beside"] + "; generated tokens, context-limit hits (right-censored in length), "
                  "repetition / degeneration stops and natural terminations reported together; natural termination "
                  "is not usable rollout",
        "diagnostics": "the step-0 hidden-state error, norms and gradient ratios, the training curves and the final KD "
                       "are diagnostics; they never stand in for the formal evaluation, set no threshold and stop or "
                       "change nothing",
        "multiplicity": src["analysis"]["multiplicity"],
        "no_rule": "single seed, exploratory: no test, winner, promotion threshold, second seed or baseline replacement"}
    out["execution"] = {"mode": "one arm, one session, one NVIDIA L40S (V3-MSE-R's single-arm chain); no pair, no "
                                "shared GPU",
                        "settings": {"path": rel(EXECUTION), "rule": "U-FL's execution-only options, unchanged"}}
    out["not_authorized"] = list(md["not_authorized"])
    out["authorizes"] = f"nothing: a {TRAIN_KIND} grant would fund the one training session"
    return out


def write_design(root: Path = REPO) -> dict:
    d = design_doc(root)
    (Path(root) / rel(DESIGN)).write_text(dumps(d))
    return d


def design_problems(root: Path = REPO) -> list[str]:
    p = Path(root) / rel(DESIGN)
    if not p.is_file():
        return [f"{rel(DESIGN)} is not written"]
    return [] if p.read_text() == dumps(design_doc(root)) else [f"{rel(DESIGN)} is not the generated design"]


#: every key of the FL design this design may change, with why (design_diff refuses any other)
ALLOWED = {
    "schema": "this design's own schema",
    "status": "this design's own status",
    "derived_from_fl": "names the design it is derived from",
    "merge": "names the merge design and the build kind",
    "arms": "the one new arm replaces the FL arms (its init; everything else of the arm is U-FL's)",
    "training.unit_order": "the one arm",
    "training.plans": "the arm's plan path",
    "training.seed_decision": "the arm and the kind of this round (seed 20260726 unchanged)",
    "schedules": "U-FL's schedule alone (R-FL's is not this round's)",
    "storage.phase_2_finals": "the arm's final on the relay",
    "storage.parallel": "one arm: no shared relay lock",
    "comparator": "U-FL (the direct comparator), V3-MSE-R and R (references), all reused",
    "analysis": "the comparison of the brief (the new arm against U-FL, both modes)",
    "execution": "one arm, one session",
    "not_authorized": "this round's exclusions",
    "authorizes": "the kind of this round",
}
#: the arm entry's leaves that may differ from U-FL's (everything else of the arm is U-FL's)
ARM_ALLOWED = ("label", "base", "init")


def _flat(o, prefix: str = "") -> dict:
    from stages.depth_recurrence import v3_mse_fl as FL
    return FL._flat(o, prefix)


def design_diff(root: Path = REPO) -> dict:
    """Field by field: this design against the FL design (every changed leaf under an ALLOWED key with its reason), and
    the arm's entry against U-FL's (every changed leaf named, each under ARM_ALLOWED)."""
    md = merge_design(root)
    src = imported("fl_training_design", root, md)
    new = design_doc(root)
    a, b = _flat(src), _flat(new)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))

    def key_of(path: str) -> str | None:
        return next((k for k in sorted(ALLOWED, key=len, reverse=True) if path == k or path.startswith(k + ".")), None)
    rows = [{"field": f, "fl": a.get(f, "<absent>"), "this": b.get(f, "<absent>"), "allowed_by": key_of(f),
             "why": ALLOWED.get(key_of(f) or "")} for f in changed if not f.startswith("arms.")]
    sa, na = _flat(src["arms"][UFL_ARM]), _flat(new["arms"][ARM])
    arm_rows = [{"field": f, "u_fl": sa.get(f, "<absent>"), "this": na.get(f, "<absent>")}
                for f in sorted(set(sa) | set(na)) if sa.get(f, "<absent>") != na.get(f, "<absent>")]
    arm_outside = [r["field"] for r in arm_rows if not any(r["field"] == k or r["field"].startswith(k + ".")
                                                           for k in ARM_ALLOWED)]
    return {"schema": "aadistill.stage1.depth_recurrence.ufl_merge_design_diff/v1",
            "fl_design": md["imports"]["fl_training_design"], "design": rel(DESIGN),
            "changed": rows, "outside_allowed": [r["field"] for r in rows if r["allowed_by"] is None],
            "arm_against_u_fl": arm_rows, "arm_fields_allowed": list(ARM_ALLOWED), "arm_outside_allowed": arm_outside,
            "allowed": ALLOWED,
            "rule": "the science may change only by the init (its method and weights) and the run identities, "
                    "placement and comparator; the recipe, data, steps, loss, monitor, structure, evaluation and "
                    "execution settings are U-FL's leaf for leaf"}


# ---- the init record (after the build) --------------------------------------------------------------------------

def adopt(out: Path, root: Path = REPO) -> Path:
    """The build session's COMPLETE init record (its secured ``out``) adopted as ``inits/UFLM/merge_record.json``,
    refused unless trainable (`merge_record_problems`) and built under this tree's merge design and code."""
    rec = read_json(out_record(out))
    bad = merge_record_problems(rec)
    md_sha = sha256_file(Path(root) / rel(MERGE_DESIGN))
    if rec.get("merge_design_sha256") != md_sha:
        bad.append("built under another merge design")
    mi = method_identity()
    parts = (rec.get("identity") or {}).get("parts") or {}
    if (parts.get("statistics_code"), (parts.get("merge") or {}).get("candidate_code")) != (
            mi["statistics"]["sha256"], mi["candidate"]["sha256"]):
        bad.append("built under other statistics or candidate code than this tree's")
    if bad:
        raise MergeError(f"{out_record(out)} is not adoptable: {bad}")
    p = Path(root) / rel(MERGE_RECORD)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dumps(rec))
    return p


def init_record(root: Path = REPO, merge_rec: dict | None = None) -> dict:
    """``inits/UFLM/init_record.json`` in `depth_recurrence.schedule`'s schema (U-FL's record's shape): the merged init's
    weights and verified relay copy, U-FL's recurrent config (the init's config.json is U-FL's file), U-FL's schedule;
    its identity the execution digest. Refused before the build is adopted."""
    from stages.depth_recurrence import schedule as SCH
    if merge_rec is None:
        p = Path(root) / rel(MERGE_RECORD)
        if not p.is_file():
            raise MergeError(f"no {rel(MERGE_RECORD)}: the {BUILD_KIND} session has not built the init")
        merge_rec = read_json(p)
    bad = merge_record_problems(merge_rec)
    if bad:
        raise MergeError(f"the merge record is not trainable: {bad}")
    md = merge_design(root)
    ufl = imported("ufl_init_record", root, md)
    ck = merge_rec["checkpoint"]
    w = ck["files_sha256"]["model.safetensors"]
    if ck["files_sha256"]["config.json"] != ufl_init_files(root, md)["config.json"]:
        raise MergeError("the merged init's config.json is not U-FL's file")
    cfg = ufl["execution"]["config"]
    if sha256_file(Path(root) / cfg["path"]) != cfg["sha256"]:
        raise MergeError(f"{cfg['path']} is not U-FL's recurrent config")
    digest = SCH.execution_digest(w, cfg["sha256"])
    mp = Path(root) / rel(MERGE_RECORD)
    return {"schema": SCH.SCHEMA, "status": "COMPLETE", "arms": [ARM], "path": BASE,
            "root_teacher": merge_rec["root_teacher"],
            "commit": {"selected_rows": [{"state_id": f"recurrent_{BASE.lower()}/{digest[:32]}",
                                          "path": f"the {BASE} base (U-FL's spans, M-align-eq) executed on U-FL's "
                                                  "36-logical-layer schedule",
                                          "artifact_digest": digest, "single_shard_sha256": w}]},
            "checkpoint": {"artifact_digest": digest, "artifact_digest_rule": "execution_digest: sha256 over the "
                           "weights' and the config file's sha256 (identify_checkpoint's digest is the base's)",
                           "shards": [{"filename": "model.safetensors", "sha256": w,
                                       "size_bytes": int(ck["bytes"]["model.safetensors"])}],
                           "files_sha256": {"model.safetensors": w, "config.json": cfg["sha256"]},
                           "num_parameters": int(ck["num_parameters"]), "base_artifact_digest": ck["artifact_digest"]},
            "execution": {**{k: ufl["execution"][k] for k in ("layer_to_block", "root_layer_of_layer",
                                                              "n_logical_layers", "n_parameter_blocks", "spans",
                                                              "executions_per_block")},
                          "config": dict(cfg)},
            "base": {"init_record": {"path": rel(MERGE_RECORD),
                                     "sha256": sha256_file(mp) if mp.is_file() else canonical_sha256(merge_rec)},
                     "arm": ARM, "artifact_digest": ck["artifact_digest"]},
            "fixed_by": f"{rel(DESIGN)} :: arms.{ARM}.base = {BASE}",
            "relay": {"init": merge_rec["relay"]["init"]},
            "staging": "the pod fetches the merged init's relay copy (its weights and config, re-hashed) and writes "
                       "U-FL's recurrent config over the config (depth_merge.train_driver.stage_init)"}


def init_record_problems(rec: dict, root: Path = REPO) -> list[str]:
    try:
        want = init_record(root)
    except (MergeError, OSError, KeyError) as exc:
        return [f"the {BASE} init record does not derive: {exc}"]
    bad = [k for k in sorted(set(want) | set(rec)) if rec.get(k) != want.get(k)]
    return [f"the record differs from the derivation in {bad}"] if bad else []


def write_init_record(root: Path = REPO) -> Path:
    p = Path(root) / rel(INITS / "init_record.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(init_record(root), indent=1) + "\n")
    return p


# ---- the plan and its difference from U-FL's ------------------------------------------------------------------------

#: the plan leaves that may differ from U-FL's committed plan (`plan_diff`), with why
PLAN_REASONS = {
    "arm": "the arm's own name",
    "unit_order": "the arm's unit name",
    "design_sha256": "this round's training design (the FL design with the arm and its init replaced)",
    "init_record": "the arm's own recurrent init record (the merged init on U-FL's schedule)",
    "derivation_checks": "the derivation's checks name the arm's own unit",
    "engine_validation.record": "the engine check runs for this arm's own init (U-FL's PASS is about U-FL's weights)",
    "engine_validation.engine_context": "the engine check's context names this arm's init",
    "execution.source": "the arm's own execution file (U-FL's entry, the trainer environment compared equal)",
    "execution.evidence.ufl_run": "names U-FL's run the same settings trained under",
    "units.0.unit": "the arm's unit name",
    "units.0.arm": "the arm's own name",
    "units.0.initialization": "the merged init (weights, relay copy, init record) on U-FL's recurrent config",
    "units.0.config.run_name": "the arm's run name",
    "units.0.config.student_path": "where the arm's init is staged on the pod",
    "units.0.config.out_dir": "where the arm's training writes on the pod",
    "units.0.config.lineage.initialization": "the arm's init lineage (weights sha256 and record)",
    "seed_decision.decision": "this round's seed decision; the seed value itself is compared and equal",
    "seed_decision.arm": "the arm this decision covers",
    "seed_decision.kind": "the kind that trains it"}
PLAN_ALLOWED = tuple(PLAN_REASONS)
#: leaves that must stay U-FL's even under an allowed prefix (the init's mapping and recurrent config)
PLAN_PINNED = ("units.0.initialization.recurrent_config", "units.0.initialization.execution")


def ufl_plan(root: Path = REPO) -> dict:
    return imported("ufl_training_plan", root)


def plan_diff(plan: dict, root: Path = REPO) -> dict:
    """The arm's plan against U-FL's committed plan, leaf by leaf: every changed leaf must be under PLAN_ALLOWED and
    none under PLAN_PINNED; each listed with both values and its reason."""
    src = ufl_plan(root)
    a, b = _flat(src), _flat({k: v for k, v in plan.items() if k != "projected"})
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))

    def key(f):
        return next((k for k in PLAN_ALLOWED if f == k or f.startswith(k + ".")), None)
    pinned = [f for f in changed if any(f == k or f.startswith(k + ".") for k in PLAN_PINNED)]
    outside = [f for f in changed if key(f) is None] + pinned
    rows = [{"leaf": f, "u_fl": a.get(f, "<absent>"), "this_arm": b.get(f, "<absent>"), "allowed_by": key(f),
             "reason": PLAN_REASONS.get(key(f)) if key(f) and f not in pinned else "NOT ALLOWED"} for f in changed]
    return {"arm": ARM, "against": {k: imported_pin("ufl_training_plan", root)[k] for k in ("path", "sha256")},
            "leaves_compared": len(set(a) | set(b)), "changed": changed, "outside_allowed": outside,
            "pinned_unchanged": list(PLAN_PINNED), "rows": rows}


#: the review commit whose sealed projected-plan record the real plan is compared with (maintainer review of 0094f9d7)
PROJECTION_BASE = "63b86106"
PROJECTION_VS_REAL = LOGS / "results/ufl_merge_plan_vs_projection.json"
#: leaves the build changes by derivation: the training design (it carries the init's hashes), the init's execution
#: digest (from the weights' sha256) and the init record's own sha256
DERIVED_LEAVES = ("design_sha256", "init_record.artifact_digest", "init_record.sha256",
                  "units.0.config.lineage.initialization.provenance.record_sha256", "units.0.initialization.artifact_digest")


def projection_vs_real(base: str = PROJECTION_BASE, root: Path = REPO) -> dict:
    """The real plan against the projection SEALED at ``base``, leaf by leaf and strict: the projection is rebuilt from
    that commit's records alone -- U-FL's committed plan with the sealed `plan_diff` rows applied (``this_arm``; a row
    ``<absent>`` removes the leaf) -- and both plans are flattened as `plan_diff` flattens them (`_flat`, the top-level
    ``projected`` marker outside both). A leaf missing on one side is ``<absent>``, never null; null is a value."""
    import hashlib
    import subprocess
    rec_path = rel(PLAN_DIFF)

    def at(path: str) -> bytes:
        return subprocess.run(["git", "show", f"{base}:{path}"], cwd=root, capture_output=True, check=True).stdout
    raw = at(rec_path)
    sealed = json.loads(raw)
    if sealed.get("kind") != "projected":
        raise MergeError(f"{base}:{rec_path} is not a projected plan's record")
    ufl_raw = at(sealed["against"]["path"])
    if hashlib.sha256(ufl_raw).hexdigest() != sealed["against"]["sha256"]:
        raise MergeError("U-FL's plan at the base is not the one the sealed record names")
    absent = "<absent>"
    u = _flat(json.loads(ufl_raw))
    proj = dict(u)
    for r in sealed["rows"]:
        if u.get(r["leaf"], absent) != r["u_fl"]:
            raise MergeError(f"the sealed row {r['leaf']} does not start from U-FL's plan")
        if r["this_arm"] == absent:
            proj.pop(r["leaf"], None)
        else:
            proj[r["leaf"]] = r["this_arm"]
    real_path = Path(root) / rel(LOGS / "plans" / f"training_plan_{ARM}.json")
    real = _flat({k: v for k, v in read_json(real_path).items() if k != "projected"})

    def cls(k):
        a, b = proj.get(k, absent), real.get(k, absent)
        if a == absent:
            return "absent_in_projection"
        if b == absent:
            return "absent_in_real"
        if isinstance(a, str) and (a == PENDING_SHA or a.rsplit("/", 1)[-1] == "PENDING"):  #: projected_merge_record's
            return "placeholder_filled"
        return "derived_from_the_build" if k in DERIVED_LEAVES else "OTHER"
    diff = sorted(k for k in set(proj) | set(real) if proj.get(k, absent) != real.get(k, absent))
    rows = [{"leaf": k, "projection": proj.get(k, absent), "real": real.get(k, absent), "class": cls(k)} for k in diff]
    summary: dict = {}
    for r in rows:
        summary[r["class"]] = summary.get(r["class"], 0) + 1
    return {"schema": "aadistill.stage1.depth_recurrence.ufl_merge_plan_vs_projection/v1",
            "base": {"commit": base, "record": rec_path, "record_sha256": hashlib.sha256(raw).hexdigest(),
                     "u_fl_plan": sealed["against"]},
            "real_plan": {"path": rel(real_path), "sha256": sha256_file(real_path)},
            "rule": "both plans flattened as plan_diff flattens them (ufl_merge._flat; the top-level 'projected' marker "
                    "outside both); the projection rebuilt from the base commit's sealed record alone (U-FL's plan with "
                    "its rows applied); a leaf missing on one side is '<absent>', never null, and null is a value",
            "leaves": {"projection": len(proj), "real": len(real)}, "differing": len(rows), "summary": summary,
            "outside_the_build": [r["leaf"] for r in rows if r["class"] in ("OTHER", "absent_in_real")], "rows": rows}


def imported_pin(name: str, root: Path = REPO) -> dict:
    return dict(merge_design(root)["imports"][name])


def plan(root: Path = REPO) -> dict:
    """The arm's training plan (`depth_merge.plan.derive`) from its recurrent init record; refused before the build."""
    from stages.depth_merge import plan as PL
    p = Path(root) / rel(INITS / "init_record.json")
    if not p.is_file():
        raise MergeError(f"no {rel(INITS / 'init_record.json')}: the {BUILD_KIND} session has not built the init")
    return PL.derive(ARM, p, root)


#: a placeholder for a hash the build has not produced yet (64 characters, never a real sha256)
PENDING_SHA = "PENDING-ufl-merge-build-" + "0" * 40


def projected_merge_record(root: Path = REPO) -> dict:
    """A merge record whose weights are PENDING: the shape `init_record` needs, every hash a placeholder, the relay copy
    at its registered prefix. For the PROJECTED plan only (`projected_plan`); never adopted, never trained from."""
    md = merge_design(root)
    files = {"model.safetensors": PENDING_SHA, "config.json": ufl_init_files(root, md)["config.json"]}
    ufl_sel = imported("ufl_selection_init_record", root, md)
    return {"schema": SCHEMA_MERGE, "status": "COMPLETE", "arm": ARM, "projected": True,
            "root_teacher": dict(ufl_sel["root_teacher"]),
            "commit": {"selected_rows": [{"state_id": f"{ARM}:PENDING", "single_shard_sha256": PENDING_SHA}]},
            "checkpoint": {"files_sha256": files, "bytes": dict(ufl_sel["checkpoint"]["bytes"]),
                           "artifact_digest": PENDING_SHA, "num_parameters": int(ufl_sel["checkpoint"]["num_parameters"])},
            "checks": {k: {"ok": True} for k in ("equivalence", "file", "reload", "recurrent")},
            "identity": {"parts": {"merge": {"method": METHOD}}},
            "relay": {"init": {"relay": ufl_sel["relay"]["init"]["relay"],
                               "prefix": f"{md['storage']['relay_prefix_root']}/{ARM}/init/PENDING",
                               "files_sha256": {f"init/{n}": x for n, x in files.items()},
                               "bytes": {f"init/{n}": int(v) for n, v in ufl_sel["checkpoint"]["bytes"].items()},
                               "verified": True, "handoff": {"verified": True}}}}


def projected_plan(root: Path = REPO) -> dict:
    """The plan derivation run NOW on a projected init record (`projected_merge_record`: the weights PENDING): every
    rule of `depth_merge.plan.derive` runs, except the init record's legality (`plan.init_problems`), which only a built
    and adopted init can pass. Its difference from U-FL's plan (`plan_diff`) is the review's; the real plan is derived
    after the build and must give the same leaves."""
    import tempfile
    from unittest import mock
    from stages.depth_merge import plan as PL
    rec = init_record(root, merge_rec=projected_merge_record(root))
    tmp_parent = Path(root) / "artifacts"                       #: git-ignored: the projection never lands in logs/
    tmp_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_parent, prefix=".ufl_merge_projected_") as tmp:
        p = Path(tmp) / "init_record.json"
        p.write_text(json.dumps(rec, indent=1) + "\n")
        with mock.patch.object(PL, "init_problems", lambda *a, **k: []):
            doc = PL.derive(ARM, p, root)
    #: the projection's temporary path read as the arm's committed one (the real plan names it)
    real = rel(INITS / "init_record.json")
    text = json.dumps(doc).replace(rel(p), real)
    doc = json.loads(text)
    doc["projected"] = ("PROJECTED: the merged init is not built; its weights' sha256 and artifact digest are "
                        f"placeholders ({PENDING_SHA[:24]}...); the init record's sha256 is the projection's")
    return doc


# ---- the quote ---------------------------------------------------------------------------------------------------------

#: the secure L40S price the quote and the hardware boundary use ($/h): V3-MSE-R's and the FL round's ceiling
#: (single_operator_budget.proposal.MAX_PRICE); the live price is read beside it
BUILD_TARGET = {"per_session_hard_cap_usd": 3.00, "ceiling_usd": 4.00, "teardown_reserve_usd": 1.00}
TRAIN_TARGET = {"per_session_hard_cap_usd": 38.00, "ceiling_usd": 38.00, "teardown_reserve_usd": 1.00}
UFL_RUN = "logs/stages/stage-1/depth_recurrence/runs/v3_mse_fl_train_20261215_153450"
DMR1_BUILD = "logs/stages/stage-1/depth_merge/runs/dmr1_merge_build_20261127_083526"


def ufl_measured(root: Path = REPO) -> dict:
    """U-FL's arm in the FL pair session, from its driver markers (minutes): the same structure, recipe and
    evaluation as this arm, on one GPU of a two-GPU pod."""
    from stages.depth_recurrence import fl_quote as FQ
    ms = FQ.markers(Path(root) / UFL_RUN / "evidence/driver.status")
    a, u = "ARM_depth_loop_ufl_mse=", UFL_UNIT

    def at(m):
        return FQ.at(ms, a + m)
    return {"run": UFL_RUN.rsplit("/", 1)[1], "engine_check": round((at("ENGINE_CHECK_PASSED") - at("ENGINE_CHECK_START")) / 60, 2),
            "training": round((at(f"TRAINED:{u}") - at(f"TRAIN_START:{u}")) / 60, 2),
            "final_durable": round((at(f"FINAL_DURABLE:{u}") - at(f"TRAINED:{u}")) / 60, 2),
            "evaluation_thinking": round((at(f"EVAL_DONE:{u}:H-T") - at(f"EVAL_START:{u}:H-T")) / 60, 2),
            "evaluation_non_thinking": round((at(f"EVAL_DONE:{u}:H-N") - at(f"EVAL_START:{u}:H-N")) / 60, 2),
            "rule": "measured in the pair session (two trainers on one two-GPU pod): read beside V3-MSE-R's "
                    "single-arm measurement, which the attempt rule uses"}


def attempt_rule(price: float) -> dict:
    """The arm's attempt rule: the FL quote's one-arm rule (`fl_quote.attempt_rules`, V3-MSE-R's MEASURED single-arm
    session: setup-to-train start, step time, both evaluations, the final's copy), the step-0 monitor node included;
    every attempt -- the first and each resume -- recomputes its terms from it (`depth_merge.attempt_budget`)."""
    from stages.depth_recurrence import fl_quote as FQ
    _pair, one = FQ.attempt_rules(FQ.v3_measured(), price)
    return one


def train_terms(plan_doc: dict, price: float, cap_usd: float, root: Path = REPO) -> dict:
    """The training session's minutes and dollars through the launcher's own arithmetic: the driver minutes the cap
    admits (integer ticks, `attempt_budget.max_driver_minutes`), the first attempt's terms (`attempt_budget.
    attempt_terms`) on the plan, and the expected cost from the measured parts."""
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.depth_recurrence import launch as L
    rule = attempt_rule(price)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, TRAIN_KIND, ARM, price)
    search = AB.max_driver_minutes(cap_usd, price, lambda m: at(m)["all_in"]["all_in_usd"])
    p = at(search["driver_minutes"])
    window = AB.session_window(hard_terminate_minutes=p["plan"].hard_terminate_minutes,
                               before_driver_minutes=p["before_driver_minutes"], plan=plan_doc)
    first = AB.attempt_terms(rule, driver_minutes=search["driver_minutes"], state=AB.resume_state(None, plan_doc),
                             session=window)
    m = FQ.v3_measured()
    u = ufl_measured(root)
    tr = m["training"] + 40 / 60                                          #: + the step-0 monitor node
    parts = {"setup_to_train_start": round(m["setup_to_train_start"], 2), "training": round(tr, 2),
             "final_durable": round(m["final_durable"], 2), "evaluation_thinking": round(m["evaluation_thinking"], 2),
             "evaluation_non_thinking": round(m["evaluation_non_thinking"], 2), "session_end": round(m["session_end"], 2)}
    expected_driver = round(sum(parts.values()), 1)
    setup = m["setup"]
    disk = p["launch"].disk_gb
    expected = FQ.expected_usd(expected_driver, setup, price, 1, disk)
    return {"price_per_hour": price, "attempt_rule": rule, "parts_minutes_expected": parts,
            "driver_minutes_expected": expected_driver, "create_to_setup_done_minutes": round(setup, 2),
            "expected_usd": expected, "ufl_measured_beside": u,
            "driver_minutes": search["driver_minutes"], "driver_search": search,
            "launcher": {"setup_minutes": p["launch"].setup_minutes, "contingency_fraction": p["launch"].contingency_fraction,
                         "disk_gb": disk, "expected_minutes": round(p["plan"].expected_minutes, 2),
                         "soft_stop_minutes": round(p["plan"].soft_stop_minutes, 2),
                         "hard_terminate_minutes": round(p["plan"].hard_terminate_minutes, 2), "all_in": p["all_in"],
                         "before_driver_minutes": p["before_driver_minutes"]},
            "unit_deadline_hours": first["unit_deadline_hours"], "first_attempt": first,
            "basis": "expected: V3-MSE-R's MEASURED single-arm session part by part (fl_quote.v3_measured) + 0.67 min "
                     "for the step-0 monitor node; U-FL's measured arm (pair session) beside it; bounded: the launcher's "
                     "arithmetic at the cap (setup 25 min, 5% contingency, the container disk) and the attempt rule"}


def build_terms(price: float, cap_usd: float, root: Path = REPO) -> dict:
    """The build session's minutes and dollars: DMR1 V1's MEASURED build of the same arithmetic (statistics, 20 pair
    alignments, the candidate, the relay copy) part by part, the statistics scaled to 34 layers; the driver minutes
    1.5 x the expected + 15 min, inside the cap by the launcher's own arithmetic."""
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.depth_recurrence import launch as L
    md = merge_design(root)
    b = md["build"]["measured_basis"]
    rep = read_json(Path(root) / DMR1_BUILD / "evidence/report.json")
    dm = read_json(Path(root) / b["record"])
    ses = read_json(Path(root) / DMR1_BUILD / "runtime/session.json")
    stat_min = float(dm["statistics"]["seconds"]) / 60 * 34 / 29              #: 34 layers here, 29 in DMR1 V1
    align_min = float(dm["statistics"]["alignment_seconds"]) / 60 * len(pairs(spans(root, md))) / 20
    started, finished = (time.mktime(time.strptime(rep[k], "%Y-%m-%dT%H:%M:%SZ")) for k in ("started_utc", "finished_utc"))
    dmr1_driver = (finished - started) / 60
    other = dmr1_driver - (float(dm["statistics"]["seconds"]) + float(dm["statistics"]["alignment_seconds"])) / 60
    parts = {"teacher_load_contract_checks": 3.0, "statistics": round(stat_min, 2), "alignments": round(align_min, 2),
             "equivalence_candidate_save_checks_relay": round(max(other - 3.0, 5.0), 2), "report": 0.5}
    expected_driver = round(sum(parts.values()), 1)
    setup = float(b["elapsed_minutes"]) - dmr1_driver
    at = S.launcher_pricing(L.VARIANT, L.Authorization, BUILD_KIND, None, price)
    rule_minutes = round(1.5 * expected_driver + 15.0, 1)
    search = AB.max_driver_minutes(cap_usd, price, lambda m: at(m)["all_in"]["all_in_usd"])
    driver = min(rule_minutes, search["driver_minutes"])
    p = at(driver)
    disk = p["launch"].disk_gb
    return {"price_per_hour": price, "parts_minutes_expected": parts, "driver_minutes_expected": expected_driver,
            "create_to_driver_start_minutes": round(setup, 2),
            "expected_usd": FQ.expected_usd(expected_driver, setup, price, 1, disk),
            "rule_minutes": rule_minutes, "driver_minutes": driver, "driver_search_at_cap": search,
            "launcher": {"setup_minutes": p["launch"].setup_minutes, "contingency_fraction": p["launch"].contingency_fraction,
                         "disk_gb": disk, "expected_minutes": round(p["plan"].expected_minutes, 2),
                         "soft_stop_minutes": round(p["plan"].soft_stop_minutes, 2),
                         "hard_terminate_minutes": round(p["plan"].hard_terminate_minutes, 2), "all_in": p["all_in"],
                         "within_cap": p["all_in"]["all_in_usd"] <= cap_usd},
            "measured_in": {"run": b["run"], "statistics_seconds": dm["statistics"]["seconds"],
                            "alignment_seconds": dm["statistics"]["alignment_seconds"], "driver_minutes": round(dmr1_driver, 2),
                            "elapsed_minutes": b["elapsed_minutes"], "all_in_usd": b["all_in_usd"],
                            "pod_created_to_driver_start_minutes": round(setup, 2), "price_per_hour": ses["cost"]["price_per_hour"]},
            "basis": "MEASURED (DMR1 V1's build, one L40S, the same statistics code, 20 pairs): the statistics scaled "
                     "by layers (34 / 29: an ESTIMATE), the alignments by pairs (20 / 20), the rest (equivalence, "
                     "candidate, save, checks, relay copy and handoff) as measured; the recurrent reload check and "
                     "the singleton digest checks add under a minute (ESTIMATE). Bound: 1.5 x expected + 15 min"}


def archive_object(which: str, run_id: str | None = None, root: Path = REPO) -> dict:
    """One of this round's weights as a relocation object (`relocate_dms_option_a.py --ufl-merge`): every fact from
    the merge design's archive plan (``storage.archive``), the weights' sha256 prefix and the producer from the sealed
    record itself (the build's adopted merge record; the training session's ``final.json``)."""
    md = merge_design(root)
    ar = md["storage"]["archive"]
    if which not in ar["objects"]:
        raise MergeError(f"{which!r} is not one of {sorted(ar['objects'])}")
    o = dict(ar["objects"][which])
    if which == "final":
        if not run_id:
            raise MergeError("the final is named by its training session's run id")
        o["sealed"] = o["sealed"].replace("<run_id>", run_id)
    p = Path(root) / o["sealed"]
    if not p.is_file():
        raise MergeError(f"no {o['sealed']}: the {which} does not exist yet")
    rec = read_json(p)
    x = rec
    for k in (o["key"] or "").split(".") if o["key"] else ():
        x = x[k]
    o.update(store=ar["store"], sha256_prefix=x["files_sha256"][o["weights"]][:8],
             producer_run=run_id if which == "final" else rec.get("run_id"), experiment=f"depth_recurrence ({ROUND})",
             results=o["sealed"], record=rel(LOGS / "storage" / "relocation_ufl_merge.json"),
             tombstone_prefix=f"relay_ufl_merge_{which}", decision=ar["decision"],
             reason=f"relocation to the dev box ({ROUND}'s archive plan): {ar['rule']}")
    o["retire_gate"] = o["relay_copy_removed"]
    if which == "final":
        o["final_sha256"] = x["files_sha256"][o["weights"]]
    return o


def retire_problems(which: str, run_id: str | None = None, root: Path = REPO) -> list[str]:
    """Why the relay copy of ``which`` must stay (empty: it may go, the relocation tool's own checks still to pass):
    the init's until a training session closed the unit out (`training_closed_out`); the final's until a session
    closed out THIS final evaluated in both modes under its training plan (`final_evaluated`): until then a resume
    attempt reads the final from the relay (`train_driver.final_record` / `restore_final`)."""
    if which == "init":
        return [] if training_closed_out(root) else [
            f"no {TRAIN_KIND} session closed out with {ARM}'s unit COMPLETE: the init's relay copy is the training's "
            "input until then"]
    o = archive_object(which, run_id, root)
    done, why = final_evaluated(run_id, o["final_sha256"], root)
    return [] if done else [f"no {TRAIN_KIND} session closed out {UNIT}'s final {o['final_sha256'][:16]} evaluated in "
                            f"both modes under its training plan: a resume attempt reads it from the relay until then",
                            *(f"{r}: {'; '.join(b)}" for r, b in sorted(why.items()))]


def _closeouts(root: Path) -> list[tuple[str, dict]]:
    """Every closeout record of this round's training kind: (the run id its directory names, the record)."""
    return [(p.parent.parent.name, read_json(p)) for p in
            sorted((Path(root) / rel(LOGS) / "runs").glob(f"{TRAIN_KIND}_*/closeout/session_completion.json"))]


def training_closed_out(root: Path = REPO) -> str | None:
    """The run id of the training session whose closeout found this arm's unit complete, or None: the init's relay
    copy is the input of a fresh attempt and of any retry until then."""
    for _, doc in _closeouts(root):
        if (doc.get("kind"), doc.get("arm"), doc.get("status"), doc.get("unfinished")) == (TRAIN_KIND, ARM, "COMPLETE", {}):
            return doc.get("run_id")
    return None


def granted_plan(run_id: str, root: Path = REPO) -> dict | None:
    """The training plan a session of this round ran: its grant's (``governance/authorization.json ::
    stage_conditions``, path and sha256: what the issuer bound and a resume's manifest checks), or None."""
    p = Path(root) / rel(LOGS) / "runs" / run_id / "governance" / "authorization.json"
    c = (read_json(p).get("stage_conditions") or {}) if p.is_file() else {}
    return {"plan": c["plan"], "plan_sha256": c["plan_sha256"]} if c.get("plan") and c.get("plan_sha256") else None


def evaluated_problems(doc: dict, run_id: str, final_sha256: str, plan: dict, root: Path = REPO) -> list[str]:
    """Why one closeout record (``runs/<run_id>/closeout/session_completion.json``, `depth_merge.session.completion`)
    does not show THIS final evaluated: the session COMPLETE with nothing unfinished; its completion check
    (`completion.session`) finding ``UNIT``'s final to be this sha256 without problems and each mode's set complete
    and bound to this unit, this mode and these weights; and its grant the same training plan (path and sha256)."""
    bad = []
    if (doc.get("run_id"), doc.get("kind"), doc.get("arm")) != (run_id, TRAIN_KIND, ARM):
        bad.append(f"the record is {doc.get('run_id')} / {doc.get('kind')} / {doc.get('arm')}, not {run_id}'s "
                   f"{TRAIN_KIND} / {ARM}")
    if doc.get("status") != "COMPLETE" or doc.get("unfinished"):
        bad.append(f"status {doc.get('status')}, unfinished {sorted(doc.get('unfinished') or {})}")
    ses = doc.get("session") or {}
    if ses.get("arm") != ARM or ses.get("complete") is not True:
        bad.append("its completion check is not this arm's, complete")
    fin = (ses.get("finals") or {}).get(UNIT) or {}
    if fin.get("problems") or fin.get("model_safetensors_sha256") != final_sha256:
        bad.append(f"its {UNIT} final is {str(fin.get('model_safetensors_sha256'))[:16]} "
                   f"(problems {fin.get('problems')}), not {final_sha256[:16]}")
    for m in read_json(Path(root) / rel(DESIGN))["evaluation"]["protocol"]["modes"]:
        st = (ses.get("sets") or {}).get(f"{TARGET}/{m}") or {}
        b = st.get("binding") or {}
        got = (b.get("unit"), b.get("mode"), (b.get("weights_sha256") or {}).get("model.safetensors"))
        if st.get("complete") is not True or got != (UNIT, m, final_sha256):
            bad.append(f"{m}: complete={st.get('complete')}, bound to {got[0]} / {got[1]} / {str(got[2])[:16]}")
    if granted_plan(run_id, root) != plan:
        bad.append(f"its grant's training plan {granted_plan(run_id, root)} is not the final's {plan}")
    return bad


def final_evaluated(producer_run: str, final_sha256: str, root: Path = REPO) -> tuple[str | None, dict[str, list[str]]]:
    """(the run id of a training session whose closeout shows THIS final -- ``model.safetensors`` sha256
    ``final_sha256``, which ``producer_run`` trained -- evaluated in both modes under ``producer_run``'s training plan,
    or None; why each other closeout does not). The session may be the producing attempt or a later legal attempt that
    took the same final over (a resume): only the final, the unit and the plan bind, never a run id."""
    plan = granted_plan(producer_run, root)
    if plan is None:
        return None, {producer_run: ["no grant record with its training plan (governance/authorization.json :: "
                                     "stage_conditions.plan, plan_sha256): the final's plan is unknown"]}
    why = {}
    for rid, doc in _closeouts(root):
        bad = evaluated_problems(doc, rid, final_sha256, plan, root)
        if not bad:
            return rid, {}
        why[rid] = bad
    return None, why


def storage_terms(plan_doc: dict, relay_live: dict | None, dev_box: dict | None, root: Path = REPO) -> dict:
    """Where every byte of the round sits, stage by stage, on the relay and on the dev box (the merge design's archive
    plan, ``storage.archive``), against the live headroom and free space: the build's products, the training session's
    own relay arithmetic (`session.training_relay_need`: the save-point rotation, unchanged), and the closeouts that move
    the init and the final to the dev box. The container disks are the pods'."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    md = merge_design(root)
    st, ar = md["storage"], md["storage"]["archive"]
    init_bytes = sum(int(v) for v in imported("ufl_selection_init_record", root, md)["checkpoint"]["bytes"].values())
    stats_bound = int(st["statistics_bytes_bound"])
    need = S.training_relay_need(ARM, plan_doc, {})
    final_bytes = int(need["admission_sizes"]["final_fp32"])
    archive_bytes = int(need["archive_bytes"])
    gib = 2 ** 30

    def g(x):
        return None if x is None else round(x / gib, 3)
    head = (relay_live or {}).get("headroom_bytes")
    used = (relay_live or {}).get("used_bytes")
    #: once the build is adopted its objects are on the relay, inside the live reading, the init at its written size:
    #: nothing is subtracted again (2026-12-18: the first quote after the build counted the init twice)
    mrec = Path(root) / rel(MERGE_RECORD)
    adopted = mrec.is_file()
    if adopted:
        init_bytes = sum(int(v) for v in read_json(mrec)["relay"]["init"]["bytes"].values())
    pending = 0 if adopted else init_bytes + stats_bound
    after_build = None if head is None else head - pending
    #: the relay's use after the closeout: today's reading, less the round's objects in it that the closeout removes
    #: (the init, once on the relay), plus what the round adds and keeps (the closeout archive; the statistics file
    #: only while it is not on the relay yet). The save points and the final come and go inside the session.
    used_after = None if used is None else (used - init_bytes + archive_bytes if adopted
                                            else used + stats_bound + archive_bytes)
    slack = None if after_build is None else after_build - int(need["need_bytes"])
    held = {"build": init_bytes + stats_bound,
            "training_peak": init_bytes + stats_bound + int(need["peak_bytes"]),
            "training_end": init_bytes + stats_bound + final_bytes + archive_bytes,
            "after_closeout_archived": stats_bound + archive_bytes,
            "after_closeout_if_not_archived": init_bytes + stats_bound + final_bytes + archive_bytes}
    relay = {"live": relay_live, "build_adds_bytes": init_bytes + stats_bound,
             "build_adds": {"init": init_bytes, "statistics_bound": stats_bound},
             "build_on_relay": adopted, "build_pending_bytes": pending,
             "training_need": {k: v for k, v in need.items() if k != "trace"},
             "round_holds_bytes": held, "round_holds_gib": {k: g(v) for k, v in held.items()},
             "headroom_after_build_bytes": after_build, "headroom_after_build_gib": g(after_build),
             "training_fits_after_build": None if after_build is None else after_build >= need["need_bytes"],
             "rotation_peak_slack_gib": g(slack),
             "slack_note": "the room left at the training's save-point rotation peak (two save points while the next is "
                           "handed off, plus the registered margin), the init and the statistics already held; it is "
                           "the peak's margin, not what the round keeps",
             "permanent_after_closeout_gib": g(held["after_closeout_archived"]),
             "permanent_after_closeout_if_not_archived_gib": g(held["after_closeout_if_not_archived"]),
             "used_after_closeout_gib": g(used_after),
             "used_after_closeout_rule": "the live reading, less the round's objects in it that the closeout removes "
                                         "(the init once on the relay), plus the closeout archive (and the statistics "
                                         "file while it is not on the relay yet)",
             "holds": ar["relay_holds"], "stays": ar["stays_on_relay"],
             "rule": "the build adds the merged init (U-FL's init size: the same tensors, dtype and config; once "
                     "adopted, its written size, already inside the live reading) and its statistics file (bound); the "
                     "training session's need is the launch gate's own (rotation peak, "
                     "final beside one save point, the closeout archive, the margin, each object at formula + "
                     "allowance); every launch re-asks the live headroom"}
    ev = {"build": S.evidence_bound_gib(BUILD_KIND, L.VARIANT), "train": S.evidence_bound_gib(TRAIN_KIND, L.VARIANT)}
    adds = {"build_evidence": int(ev["build"] * gib), "init_archive": init_bytes,
            "training_evidence": int(ev["train"] * gib), "final_archive": final_bytes}
    def kept_here(which: str) -> bool:
        o = ar["objects"][which]
        p = Path(root) / o["retention"]
        e = (read_json(p).get("products") or {}).get(o["product"]) or {} if p.is_file() else {}
        return e.get("kept_on") == "dev_box" and bool((e.get("readable") or {}).get("ok"))
    done = {"build_evidence": adopted, "init_archive": kept_here("init"),
            "training_evidence": training_closed_out(root) is not None, "final_archive": kept_here("final")}
    steps, run = [], 0
    for stage, k, what in (("download / build", "build_evidence", "the build's evidence, pulled at every poll (with "
                            "the statistics file)"),
                           ("build closeout", "init_archive", "the init fetched from the relay (relay.get moves its "
                            "cache blob: one copy on the disk at a time); its relay copy stays"),
                           ("training rotation", "training_evidence", "the training's evidence (generations, records); "
                            "the save points never leave the relay"),
                           ("training closeout", "final_archive", "the final fetched (a backup may come earlier, "
                            "once its sealed record is secured); its relay copy removed once a closed-out session "
                            "shows it evaluated in both modes, the init's once the unit is COMPLETE")):
        run += adds[k]
        steps.append({"stage": stage, "adds_bytes": adds[k], "cumulative_bytes": run, "cumulative_gib": g(run),
                      "done": done[k], "what": what})
    free = (dev_box or {}).get("free_bytes")
    reserve = int(ar["dev_box_reserve_bytes"])
    #: a stage already done is inside the live free reading: only the stages to come are subtracted from it
    remaining = sum(x["adds_bytes"] for x in steps if not x["done"])
    dev = {"live": dev_box, "store": ar["store"], "evidence_bound_gib": ev, "stages": steps, "peak_bytes": run,
           "peak_gib": g(run), "remaining_bytes": remaining, "remaining_gib": g(remaining), "reserve_bytes": reserve,
           "free_after_peak_gib": None if free is None else g(free - remaining),
           "fits": None if free is None else free - remaining >= reserve,
           "archive": {k: {x: v for x, v in o.items() if x in ("product", "retention", "expected", "fetch",
                                                                   "relay_copy_removed")}
                       for k, o in ar["objects"].items()},
           "tool": ar["tool"], "consumers": ar["consumers"],
           "rule": "the dev box keeps this round's weights for the long term: each fetched and verified before its "
                   "relay copy is removed; the peak is the sum of the stages (nothing of the round leaves the dev box), "
                   "against the live free space, the reserve kept free; the filesystem is shared with another project"}
    return {"relay": relay, "dev_box": dev,
            "container_disk_gb": {"build": md["build"]["container_disk_gb"], "train": 150,
                                  "rule": "build: the teacher (8.0 GB), U-FL's child and the merged init (4.0 GB "
                                          "each), the statistics (< 64 MiB), the environments; train: V3-MSE-R's and "
                                          "U-FL's 150 GB (the teacher, the init, one local save point and the next, "
                                          "the fp32 final and its evaluation package)"},
            "protected": st["protected"]}


def quote(live: bool = False, root: Path = REPO) -> dict:
    """Both parts of the request: the build and the training, each at its cap, with the expected cost, the storage
    and the funding position (live read-only with ``live``, else the last recorded quote's)."""
    from stages.single_operator_budget.proposal import MAX_PRICE
    price = float(MAX_PRICE)
    pos, relay, dev, l40s = None, None, None, None
    if live:
        from shared import project_position as PP
        from stages.depth_merge import storage as ST
        snap = PP._mg().provider_snapshot()
        p = PP.position(snapshot=snap)
        pos = {k: p.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd",
                                     "project_remaining_usd", "balance_usd", "account_pods", "account_volumes",
                                     "spend_per_hour")}
        relay, dev = ST.live(), ST.dev_box_live()
        l40s = live_l40s()
    elif Path(root, rel(QUOTE)).is_file():
        prev = read_json(Path(root) / rel(QUOTE))
        pos, relay, dev, l40s = (prev["position"], prev["storage"]["relay"]["live"], prev["storage"]["dev_box"]["live"],
                                 prev.get("l40s_live"))
    try:
        plan_doc, plan_kind = plan(root), "derived"
    except MergeError:
        plan_doc, plan_kind = projected_plan(root), "projected (the init is not built)"
    b = build_terms(price, BUILD_TARGET["per_session_hard_cap_usd"], root)
    t = train_terms(plan_doc, price, TRAIN_TARGET["per_session_hard_cap_usd"], root)
    need_build = BUILD_TARGET["ceiling_usd"] + BUILD_TARGET["teardown_reserve_usd"]
    need_train = TRAIN_TARGET["ceiling_usd"] + TRAIN_TARGET["teardown_reserve_usd"]
    rem = (pos or {}).get("project_remaining_usd")
    bal = (pos or {}).get("balance_usd")

    def fits(need):
        return {"need_usd": need, "project_remaining_usd": rem, "balance_usd": bal,
                "project_fits": None if rem is None else need <= rem, "balance_fits": None if bal is None else need <= bal}
    after_build_expected = None if rem is None else round(rem - b["expected_usd"], 4)
    funding = {
        "build": fits(need_build),
        "build_then_train": {**fits(need_build + need_train),
                             "shortfall_cap_usd": None if rem is None else round(max(0.0, need_build + need_train - rem), 4),
                             "shortfall_balance_usd": None if bal is None else round(max(0.0, need_build + need_train - bal), 4)},
        "train_after_expected_build": {"need_usd": need_train, "remaining_after_expected_build_usd": after_build_expected,
                                       "shortfall_usd": None if after_build_expected is None else
                                       round(max(0.0, need_train - after_build_expected), 4)},
        "rule": "each kind's ceiling plus its $1.00 teardown reserve against the project cap's remainder and the "
                "provider balance (SE.funding_problems); no cap raise or top-up is made here"}
    return {"schema": "aadistill.stage1.depth_recurrence.ufl_merge_quote/v1", "recorded_utc": utc(),
            "position": pos, "l40s_live": l40s, "price_ceiling_per_hour": price, "plan_used": plan_kind,
            "build": {"kind": BUILD_KIND, **BUILD_TARGET, "terms": b},
            "train": {"kind": TRAIN_KIND, **TRAIN_TARGET, "terms": t},
            "funding": funding, "storage": storage_terms(plan_doc, relay, dev, root),
            "estimates": ["the build's statistics time is scaled from 29 to 34 layers", "the training's expected time "
                          "is V3-MSE-R's measured single-arm session; U-FL's pair-session measurement is beside it",
                          "the merged init's own generation lengths are unknown until its evaluation (the bound allows "
                          "1.5 x V3-MSE-R's evaluation)"],
            "authorizes": "nothing"}


def live_l40s() -> dict:
    """The secure L40S price and stock from the provider's GPU listing (read-only, `runpodctl gpu list`)."""
    import subprocess
    r = subprocess.run(["runpodctl", "gpu", "list"], capture_output=True, text=True, timeout=120)
    rows = [g for g in json.loads(r.stdout) if g.get("gpuId") == "NVIDIA L40S"]
    if not rows:
        return {"read_utc": utc(), "listed": False}
    g = rows[0]
    return {"read_utc": utc(), "secure_price_per_hour": g.get("securePricePerHr"), "stock": g.get("stockStatus"),
            "datacenters": g.get("dataCenterAvailability"), "rule": "a hint: the create's own answer decides"}


def proposals(q: dict, root: Path = REPO) -> tuple[dict, dict]:
    """The two proposals (`plans/proposal_<kind>.json`, the launcher's dry-run grant): each its own ceiling, per-session
    cap and reserve, the terms above, the funding position. A proposal authorizes nothing."""
    md_sha = sha256_file(Path(root) / rel(MERGE_DESIGN))
    pos = q["position"]
    common = {"schema": "aadistill.dmr1.proposal/v1", "study": "DMR1-R", "status": "proposed",
              "recorded_utc": (pos or {}).get("fetched_utc", utc())[:10], "gpus": {"NVIDIA L40S": q["price_ceiling_per_hour"]},
              "gpu_count_max": 1, "project_cumulative_cap_usd": (pos or {}).get("project_cap_usd"),
              "position_at_proposal": pos, "decision": "PENDING", "granted_by": "nobody",
              "authorizes": "nothing: a proposal; the maintainer's grant decides"}
    b, t = q["build"]["terms"], q["train"]["terms"]
    rs, ds = q["storage"]["relay"], q["storage"]["dev_box"]
    steps = {x["stage"]: x for x in ds["stages"]}
    storage_b = {"relay_adds_bytes": rs["build_adds_bytes"], "relay_headroom_after_gib": rs["headroom_after_build_gib"],
                 "dev_box_adds_bytes": steps["build closeout"]["cumulative_bytes"],
                 "closeout": "the init fetched to the dev box and verified (the archive plan); its relay copy stays: "
                             "the training's input"}
    storage_t = {"relay_rotation_peak_slack_gib": rs["rotation_peak_slack_gib"],
                 "relay_permanent_after_closeout_gib": rs["permanent_after_closeout_gib"],
                 "dev_box_peak_gib": ds["peak_gib"], "dev_box_free_after_peak_gib": ds["free_after_peak_gib"],
                 "closeout": "the final fetched to the dev box and verified, then the final's and the init's relay "
                             "copies removed (no pod, tombstone first: the archive plan); the save points by the "
                             "existing rotation"}
    build = {**common, "kind": BUILD_KIND, "design_sha256": md_sha,
             "scope": f"{ROUND}'s init only: the alignment statistics and the M-align-eq merge of U-FL's 14 multi-member "
                      "spans from the teacher, checked, put on the relay and handed off; no training, no eval-set-1",
             "ceiling_usd": q["build"]["ceiling_usd"], "per_session_hard_cap_usd": q["build"]["per_session_hard_cap_usd"],
             "teardown_reserve_usd": q["build"]["teardown_reserve_usd"],
             "kinds": {BUILD_KIND: {"driver_minutes": b["driver_minutes"], "expected_usd": b["expected_usd"],
                                    "per_session_hard_cap_usd": q["build"]["per_session_hard_cap_usd"]}},
             "hardware": f"one NVIDIA L40S, secure cloud, at most ${q['price_ceiling_per_hour']}/h, any datacenter, "
                         f"{b['launcher']['disk_gb']} GB container disk, no network volume",
             "terms": b, "fits": q["funding"]["build"], "storage": storage_b,
             "money_rules": {"own_envelope": "its own grant; no closed grant's remainder funds anything here",
                             "cumulative": "every attempt inside the one ceiling; a later attempt reuses each persisted "
                                           "pair alignment and the statistics under the same identity",
                             "teardown_reserve": "$1.00, held outside the ceiling, never issued"}}
    train = {**common, "kind": TRAIN_KIND, "design_sha256": sha256_file(Path(root) / rel(DESIGN)),
             "scope": f"{LABEL}'s single-seed recovery ({ARM}, seed {SEED}, 9,701 steps, U-FL's recipe: 0.25 CE + KD "
                      "+ 2.5 L_MSE, the read-only gradient monitor) from the merged init, and eval-set-1 in both modes, "
                      "in ONE session with its own engine validation; U-FL's unit reused as the direct comparator",
             "ceiling_usd": q["train"]["ceiling_usd"], "per_session_hard_cap_usd": q["train"]["per_session_hard_cap_usd"],
             "teardown_reserve_usd": q["train"]["teardown_reserve_usd"],
             "kinds": {TRAIN_KIND: {"per_arm": {ARM: {"driver_minutes": t["driver_minutes"],
                                                      "expected_usd": t["expected_usd"],
                                                      "per_session_hard_cap_usd": q["train"]["per_session_hard_cap_usd"],
                                                      "unit_deadline_hours": t["unit_deadline_hours"],
                                                      "attempt_rule": t["attempt_rule"]}}}},
             "hardware": f"one NVIDIA L40S, secure cloud, at most ${q['price_ceiling_per_hour']}/h, any datacenter, "
                         "150 GB container disk, no network volume; an A100 only after a reported, measured L40S "
                         "out-of-memory",
             "terms": t, "fits": q["funding"]["build_then_train"], "plan_used": q["plan_used"], "storage": storage_t,
             "money_rules": {"own_envelope": "its own grant; the envelope counts only this kind's runs",
                             "cumulative": "every attempt of the kind inside the one ceiling: a resume restores the "
                                           "relay's last verified save point",
                             "per_attempt": "every later attempt's driver minutes and training deadline recomputed at "
                                            "issue from the cap available then (attempt_rule; depth_merge.attempt_budget)",
                             "teardown_reserve": "$1.00, held outside the ceiling, never issued"}}
    return build, train


# ---- the round's state at $0 -------------------------------------------------------------------------------------------

def check(root: Path = REPO) -> dict:
    """Everything that can be checked at $0 without the teacher: the pins, the spans, U-FL's digests, the derived
    files (execution, design), the design diff, the projected plan's diff."""
    out = {"pins": pin_problems(root)}
    sp = spans(root)
    out["spans"] = {"multi_member": len(merged_spans(sp)), "pairs": len(pairs(sp)),
                    "singletons": [list(s) for s in sp if len(s) == 1]}
    out["ufl_digests"] = len(ufl_digests(root))
    out["execution"] = execution_problems(root)
    out["design"] = design_problems(root)
    dd = design_diff(root)
    out["design_diff"] = {"changed": len(dd["changed"]), "outside_allowed": dd["outside_allowed"],
                          "arm_outside_allowed": dd["arm_outside_allowed"]}
    pd = plan_diff(projected_plan(root), root)
    out["projected_plan_diff"] = {"changed": len(pd["changed"]), "outside_allowed": pd["outside_allowed"]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("check", "spans", "execution", "design", "diff", "projected-plan", "adopt",
                                    "init-record", "plan", "quote", "proposals", "projection-diff"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--live", action="store_true", help="quote: read the provider and the relay now (read-only)")
    ap.add_argument("--out", help="adopt: the build session's secured evidence (<scr>/store/out)")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(json.dumps(check(), indent=1))
    elif a.cmd == "spans":
        sp = spans()
        print(json.dumps({"spans": [list(s) for s in sp], "pairs": [list(p) for p in pairs(sp)]}))
    elif a.cmd == "execution":
        if a.write:
            EXECUTION.write_text(dumps(execution_doc()))
        print(execution_problems())
    elif a.cmd == "design":
        d = write_design() if a.write else design_doc()
        print(json.dumps({"arms": list(d["arms"]), "problems": design_problems()}))
    elif a.cmd == "diff":
        doc = design_diff()
        if a.write:
            DESIGN_DIFF.write_text(dumps(doc))
        print(json.dumps({"changed": len(doc["changed"]), "outside_allowed": doc["outside_allowed"],
                          "arm_outside_allowed": doc["arm_outside_allowed"]}))
    elif a.cmd in ("projected-plan", "plan"):
        from stages.depth_merge import plan as PL
        doc = projected_plan() if a.cmd == "projected-plan" else plan()
        d = plan_diff(doc)
        if d["outside_allowed"]:
            raise MergeError(f"the plan differs from U-FL's outside the declared leaves: {d['outside_allowed']}")
        if a.write:
            if a.cmd == "plan":
                PL.out_path(ARM).write_text(PL.render(doc))
            PLAN_DIFF.write_text(dumps({"schema": "aadistill.stage1.depth_recurrence.ufl_merge_plan_diff/v1",
                                        "kind": "projected" if a.cmd == "projected-plan" else "derived",
                                        "plan": (doc.get("projected") if a.cmd == "projected-plan"
                                                 else {"path": rel(PL.out_path(ARM)), "sha256": sha256_file(PL.out_path(ARM))}),
                                        **d}))
        print(json.dumps({"changed": d["changed"], "outside_allowed": d["outside_allowed"]}, indent=1))
    elif a.cmd == "projection-diff":
        doc = projection_vs_real()
        if a.write:
            PROJECTION_VS_REAL.write_text(dumps(doc))
        print(json.dumps({k: doc[k] for k in ("differing", "summary", "outside_the_build")}))
    elif a.cmd == "adopt":
        print(adopt(Path(a.out)))
    elif a.cmd == "init-record":
        print(write_init_record() if a.write else json.dumps(init_record())[:400])
    elif a.cmd == "quote":
        q = quote(live=a.live)
        if a.write:
            QUOTE.write_text(dumps(q))
        print(json.dumps({"build": {k: q["build"]["terms"][k] for k in ("expected_usd", "driver_minutes")},
                          "train": {k: q["train"]["terms"][k] for k in ("expected_usd", "driver_minutes",
                                                                        "unit_deadline_hours")},
                          "funding": q["funding"]}, indent=1))
    elif a.cmd == "proposals":
        q = read_json(QUOTE)
        b, t = proposals(q)
        if a.write:
            PROPOSAL_BUILD.write_text(dumps(b))
            PROPOSAL_TRAIN.write_text(dumps(t))
        print(json.dumps({"build": b["fits"], "train": t["fits"]}, indent=1))
    return 0


if __name__ == "__main__":
    #: run as the package's module: a code identity names each function by its module (`method_identity`), so this
    #: file run as ``__main__`` would digest ``__main__.<name>`` and refuse its own build at `adopt` (2026-12-18)
    from stages.depth_recurrence import ufl_merge as _package
    raise SystemExit(_package.main())
