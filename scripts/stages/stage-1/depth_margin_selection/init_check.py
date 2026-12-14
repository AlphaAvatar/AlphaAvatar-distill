"""The verification of an init built by keeping teacher blocks verbatim (`frozen_mapping.keep_blocks`, saved by
`inits.build`), before it is handed off or marked COMPLETE (maintainer review 2026-12-15, P1-A1 / P1-A2 / P1-A3).

Nothing here knows the model, its depth or the experiment: the expected file is DERIVED from the teacher's module tree
(where its blocks and the saved sub-model sit, `layout`), the kept blocks and the serialization `inits.build` uses (the
inner model's ``save_pretrained``: names relative to it, a head tied to the embedding not written), then compared with
the file in both directions:

* `tensor_check`: every expected name present, nothing else; per tensor the dtype, shape, element count and bytes
  (``torch.equal`` over the raw bytes, and a sha256 of each tensor's bytes); the source of every block found by content
  (each block's digest against every teacher block's digest) and required to be the kept list; the endpoints, when
  required, the teacher's first and last blocks, byte for byte; the parameters COUNTED in the file against the expected
  set and the config's formula; the config against a reference config by sha256.
* `reload_check`: the saved init reloaded by the teacher's own class (``output_loading_info``): no missing, unexpected
  or mismatched key, and every parameter of the loaded model -- the tied head included -- the expected teacher bytes
  (a weight filled at random would differ); the head shares the embedding's storage.
* `forward_check`: the reloaded init's logits on a frozen calibration sequence against the teacher's with the removed
  blocks bypassed (`contribution.bypassed_blocks`), under `FORWARD_RULE` (frozen before any measurement).

`binding` ties a check to the exact artifact (weights and config sha256, teacher, kept blocks, selection identity, the
check's own code and the probe); a check document is reused on a takeover only when its binding is the record's.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from stages.depth_margin_selection.common import REPO, DMSError, canonical, sha256_bytes, sha256_file

SCHEMA = "aadistill.stage1.depth_margin_selection.init_checks/v2"
#: the code a check document is bound to (its implementation identity)
CHECK_CODE = ("scripts/stages/stage-1/depth_margin_selection/init_check.py",
              "scripts/stages/stage-1/depth_margin_selection/fl_driver.py")
#: frozen 2026-12-15, before any measurement on a GPU (maintainer review P1-A2 item 7)
FORWARD_RULE = {
    "id": "bitwise_v1",
    "pass": "every logit finite in both, and the two logits tensors bitwise equal (torch.equal in their own dtype)",
    "basis": "the init's tensors are the teacher's kept blocks byte for byte (tensor_check, reload_check); both "
             "forwards run the same class, dtype, attention implementation, device and input, so each surviving block "
             "executes the same kernels on the same values in the same order as the teacher's with the others "
             "bypassed (the bypass removes a block from the layer list: the residual stream reaches the next block "
             "unchanged). A difference is therefore a structural defect (a weight, a mapping, a config or a buffer), "
             "never accepted as numerics; no tolerance is applied and none may be chosen after a measurement",
    "on_failure": "the init is not handed off and not COMPLETE; the evidence (max difference, positions, top-1 "
                  "agreement) is kept for the diagnosis"}


def tensor_bytes(t, host: bool = True):
    """The raw bytes of a tensor (any dtype, bfloat16 included), on the host unless ``host`` is False."""
    import torch
    t = t.detach().contiguous()
    return (t.cpu() if host else t).view(torch.uint8).reshape(-1)


def tensor_sha256(t) -> str:
    return hashlib.sha256(tensor_bytes(t).numpy()).hexdigest()


def same_bytes(a, b) -> bool:
    """dtype, shape and every byte equal (compared where both live; across devices on the host)."""
    import torch
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    on = a.device == b.device
    return bool(torch.equal(tensor_bytes(a, host=not on), tensor_bytes(b, host=not on)))


def layout(adapter, teacher) -> dict:
    """Where the serialized init's names come from, read off the teacher's module tree: the sub-model `inits.build`
    saves (the inner model when there is one) and the container of the blocks (each block ``<container>.<i>``)."""
    names = {id(m): n for n, m in teacher.named_modules()}
    root = names[id(getattr(teacher, "model", teacher))]
    blocks = adapter.blocks(teacher)
    bn = [names.get(id(b)) for b in blocks]
    container = bn[0].rsplit(".", 1)[0] if bn and bn[0] and "." in bn[0] else None
    if container is None or bn != [f"{container}.{i}" for i in range(len(blocks))]:
        raise DMSError(f"the teacher's blocks are not one indexed container: {bn[:3]}...")
    if root and not container.startswith(root + "."):
        raise DMSError(f"the blocks ({container}) are not inside the saved sub-model ({root})")
    return {"root": root, "container": container, "n_blocks": len(blocks),
            "container_in_file": container[len(root) + 1:] if root else container}


def expected_state(adapter, teacher, kept: list[int]) -> dict:
    """The init file's expected tensors, derived from the teacher alone: ``{"tensors": {name in the file: (teacher
    key, teacher tensor)}, "tied_outside": {teacher key: its tied twin in the file}, "unrepresentable": [...],
    "per_block_names": [...], "layout": ...}``."""
    lay = layout(adapter, teacher)
    n = lay["n_blocks"]
    kept = [int(k) for k in kept]
    if sorted(set(kept)) != kept or not kept or kept[0] < 0 or kept[-1] >= n:
        raise DMSError(f"the kept blocks {kept} are not increasing teacher blocks of {n}")
    sd = teacher.state_dict()
    root, cont, cont_f = lay["root"], lay["container"], lay["container_in_file"]
    tensors, tied, unrep, per_block = {}, {}, [], {}
    inside = {k: t for k, t in sd.items() if not root or k.startswith(root + ".")}
    tie = bool(getattr(teacher.config, "tie_word_embeddings", False))
    for k, t in sd.items():
        if k not in inside:
            twin = [k2 for k2, t2 in inside.items() if t2.data_ptr() == t.data_ptr() and t2.shape == t.shape]
            if tie and twin:
                tied[k] = twin[0][len(root) + 1:] if root else twin[0]
            else:
                unrep.append(k)
            continue
        local = k[len(root) + 1:] if root else k
        if k.startswith(cont + "."):
            i, rest = k[len(cont) + 1:].split(".", 1)
            per_block.setdefault(int(i), set()).add(rest)
            if int(i) in kept:
                tensors[f"{cont_f}.{kept.index(int(i))}.{rest}"] = (k, t)
        else:
            tensors[local] = (k, t)
    names_per_block = sorted(per_block.get(0, set()))
    if any(sorted(per_block.get(i, set())) != names_per_block for i in range(n)):
        raise DMSError("the teacher's blocks do not all hold the same tensors")
    return {"tensors": tensors, "tied_outside": tied, "unrepresentable": unrep, "per_block_names": names_per_block,
            "layout": lay, "kept": kept}


def block_digests(state: dict, prefix: str, n: int, names: list[str]) -> list[str]:
    """sha256 over block i's tensors (in ``names`` order: each name, dtype, shape and bytes) for i < n."""
    out = []
    for i in range(n):
        h = hashlib.sha256()
        for r in names:
            t = state[f"{prefix}.{i}.{r}"]
            h.update(f"{r}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update(tensor_bytes(t).numpy())
        out.append(h.hexdigest())
    return out


def tensor_check(adapter, teacher, ckpt: Path, kept: list[int], *, reference_config_sha256: str | None = None,
                 require_endpoints: bool = True) -> dict:
    """The saved init against the file the teacher and ``kept`` imply (module docstring); ``ok`` only when every part
    holds."""
    from safetensors.torch import load_file
    from transformers import AutoConfig
    exp = expected_state(adapter, teacher, kept)
    lay, kept = exp["layout"], exp["kept"]
    n, K = lay["n_blocks"], len(kept)
    student = load_file(str(Path(ckpt) / "model.safetensors"))
    want, got = set(exp["tensors"]), set(student)
    missing, unexpected = sorted(want - got), sorted(got - want)
    dtype_bad, shape_bad, numel_bad, content_bad, per = [], [], [], [], {}
    for name in sorted(want & got):
        s, (tk, t) = student[name], exp["tensors"][name]
        if s.dtype != t.dtype:
            dtype_bad.append(name)
        if tuple(s.shape) != tuple(t.shape):
            shape_bad.append(name)
        if s.numel() != t.numel():
            numel_bad.append(name)
        same = same_bytes(s, t)
        if not same:
            content_bad.append(name)
        per[name] = {"teacher": tk, "sha256": tensor_sha256(s), "equal": same}
    #: the source of every block, found by content (independent of the names)
    pf, names = lay["container_in_file"], exp["per_block_names"]
    blocks_in_file = sorted({int(k[len(pf) + 1:].split(".", 1)[0]) for k in got if k.startswith(pf + ".")})
    t_state = {k[len(lay["root"]) + 1:] if lay["root"] else k: v for k, v in teacher.state_dict().items()}
    t_dig = block_digests(t_state, pf, n, names)
    try:
        s_dig = block_digests(student, pf, K, names)
    except KeyError as exc:
        s_dig, found = None, f"a block tensor is missing: {exc}"
    if s_dig is not None:
        found = [[i for i, d in enumerate(t_dig) if d == x] for x in s_dig]
    mapping_ok = s_dig is not None and found == [[k] for k in kept]
    endpoints = {"required": bool(require_endpoints), "teacher_first": 0, "teacher_last": n - 1,
                 "first": {"block": 0, "teacher_block": kept[0],
                           "found": found[0] if isinstance(found, list) else None},
                 "last": {"block": K - 1, "teacher_block": kept[-1],
                          "found": found[-1] if isinstance(found, list) else None}}
    for e, t_want in (("first", 0), ("last", n - 1)):
        b = endpoints[e]["block"]
        bt = [nm for nm in want if nm.startswith(f"{pf}.{b}.")]
        endpoints[e]["verbatim"] = bool(bt) and all(per.get(nm, {}).get("equal") for nm in bt)
        endpoints[e]["is_teacher_" + e] = endpoints[e]["teacher_block"] == t_want and endpoints[e]["found"] == [t_want]
    ends_ok = (not require_endpoints) or all(endpoints[e]["verbatim"] and endpoints[e]["is_teacher_" + e]
                                             for e in ("first", "last"))
    cfg = AutoConfig.from_pretrained(str(ckpt))
    spec = adapter.spec_from_config(cfg)
    counted = sum(int(t.numel()) for t in student.values())
    expected_n = sum(int(t.numel()) for _k, t in exp["tensors"].values())
    formula = int(adapter.param_count(spec))
    head = {"teacher_tied": bool(getattr(teacher.config, "tie_word_embeddings", False)),
            "init_tied": bool(getattr(cfg, "tie_word_embeddings", False)),
            "tied_outside_file": exp["tied_outside"], "unrepresentable": exp["unrepresentable"]}
    head_ok = not exp["unrepresentable"] and head["teacher_tied"] == head["init_tied"]
    cfg_sha = sha256_file(Path(ckpt) / "config.json")
    depth_ok = int(getattr(cfg, "num_hidden_layers", -1)) == K and blocks_in_file == list(range(K))
    out = {"schema": SCHEMA, "layout": lay, "kept": kept, "n_teacher_blocks": n,
           "tensors_expected": len(want), "tensors_in_file": len(got), "missing": missing, "unexpected": unexpected,
           "dtype_mismatch": dtype_bad, "shape_mismatch": shape_bad, "numel_mismatch": numel_bad,
           "content_mismatch": content_bad, "equal": sum(1 for v in per.values() if v["equal"]),
           "blocks_in_file": blocks_in_file, "mapping": [[b, kept[b]] for b in range(K)],
           "mapping_found_by_content": found, "mapping_ok": mapping_ok,
           "endpoints": endpoints, "endpoints_ok": ends_ok, "head": head, "head_ok": head_ok,
           "parameters": {"counted_in_file": counted, "expected_from_teacher": expected_n, "config_formula": formula,
                          "agree": counted == expected_n == formula},
           "config_sha256": cfg_sha, "config_layers": int(getattr(cfg, "num_hidden_layers", -1)), "depth_ok": depth_ok,
           "tensor_sha256": {k: v["sha256"] for k, v in sorted(per.items())},
           "comparison": "per tensor: dtype, shape, element count and the raw bytes (torch.equal over a uint8 view); "
                         "each block's source found by a sha256 over its tensors against every teacher block"}
    if reference_config_sha256 is not None:
        out["config_reference_sha256"] = reference_config_sha256
        out["config_is_reference"] = cfg_sha == reference_config_sha256
    out["ok"] = bool(not missing and not unexpected and not dtype_bad and not shape_bad and not numel_bad
                     and not content_bad and mapping_ok and ends_ok and head_ok and depth_ok
                     and out["parameters"]["agree"] and out.get("config_is_reference", True))
    return out


def reload_check(adapter, teacher, ckpt: Path, kept: list[int], device="cpu"):
    """(result, the reloaded model on ``device``): the init loaded by the teacher's own class and terms; every
    parameter and persistent buffer of the loaded model is the expected teacher tensor byte for byte (so nothing was
    filled at random); the tied head shares the embedding's storage."""
    import torch
    exp = expected_state(adapter, teacher, kept)
    root = exp["layout"]["root"]
    attn = getattr(teacher.config, "_attn_implementation", None) or "sdpa"
    dtype = next(teacher.parameters()).dtype
    child, info = type(teacher).from_pretrained(str(ckpt), dtype=dtype, attn_implementation=attn,
                                                output_loading_info=True)
    child = child.to(device).eval()
    info = {k: sorted(str(x) for x in (v or [])) for k, v in dict(info).items()}
    want = {(f"{root}.{k}" if root else k): t for k, (_tk, t) in exp["tensors"].items()}
    tied_keys = set(exp["tied_outside"])
    bad, untied, absent = [], [], []
    sd = child.state_dict()
    for k, t in sd.items():
        if k in want:
            if not same_bytes(t, want[k]):
                bad.append(k)
        elif k in tied_keys:
            twin = f"{root}.{exp['tied_outside'][k]}" if root else exp["tied_outside"][k]
            if twin not in sd or sd[twin].data_ptr() != t.data_ptr():
                untied.append(k)
            if not same_bytes(t, teacher.state_dict()[k]):
                bad.append(k)
        else:
            bad.append(k)
    absent = sorted(set(want) - set(sd))
    res = {"class": type(teacher).__name__, "dtype": str(dtype).replace("torch.", ""), "attention": attn,
           "loading_info": info, "parameters_loaded": int(sum(p.numel() for p in child.parameters())),
           "not_teacher_bytes": sorted(bad), "absent": absent, "head_not_tied": untied,
           "layers": int(child.config.num_hidden_layers)}
    res["ok"] = bool(not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                     and not bad and not absent and not untied and res["layers"] == len(kept))
    return res, child


def forward_check(adapter, teacher, child, kept: list[int], ids, device, chunk: int = 512) -> dict:
    """`FORWARD_RULE` on ``ids``: the reloaded init's logits against the teacher's with the removed blocks bypassed."""
    import torch
    from aadistill.initialization.statistics.contribution import bypassed_blocks
    n = len(adapter.blocks(teacher))
    skip = frozenset(i for i in range(n) if i not in set(int(k) for k in kept))
    x = torch.tensor([list(ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        a = child(input_ids=x, use_cache=False).logits
        with bypassed_blocks(teacher, skip):
            b = teacher(input_ids=x, use_cache=False).logits
    fa, fb = bool(torch.isfinite(a).all()), bool(torch.isfinite(b).all())
    equal = bool(a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b))
    mx, differing, agree = 0.0, 0, 0
    for s in range(0, a.shape[1], chunk):
        da = a[:, s:s + chunk].float()
        db = b[:, s:s + chunk].float()
        d = (da - db).abs()
        mx = max(mx, float(torch.nan_to_num(d, nan=float("inf")).max()))
        differing += int((d > 0).any(-1).sum())
        agree += int((da.argmax(-1) == db.argmax(-1)).sum())
    del a, b
    return {"rule": FORWARD_RULE["id"], "tokens": len(ids), "ids_sha256": sha256_bytes(canonical(list(map(int, ids))).encode()),
            "logits_dtype": str(child.dtype).replace("torch.", ""), "finite_init": fa, "finite_teacher": fb,
            "bitwise_equal": equal, "max_abs_diff": mx, "positions_differing": differing,
            "top1_agreement": agree / max(1, len(ids)), "ok": bool(fa and fb and equal)}


def _free(device) -> None:
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.empty_cache()


def code_identity(root: Path = REPO) -> dict:
    return {p: sha256_file(Path(root) / p) for p in CHECK_CODE}


def binding(rec: dict, probe_ids_sha256: str, code: dict) -> dict:
    """What a check document is about: the artifact (weights, config, artifact digest), its teacher, its kept blocks,
    its selection identity, the check's code and the probe."""
    ck, s = rec["checkpoint"], rec.get("search") or {}
    kept = [int(k) for k in ck["kept"]]
    return {"arm": rec["arm"], "weights_sha256": ck["files_sha256"]["model.safetensors"],
            "config_sha256": ck["files_sha256"]["config.json"], "artifact_digest": ck["artifact_digest"],
            "kept": kept, "kept_sha256": sha256_bytes(canonical(kept).encode()),
            "selection_identity_sha256": s.get("identity_sha256"), "journal_sha256": s.get("journal_sha256"),
            "teacher": {k: (rec.get("root_teacher") or {}).get(k) for k in ("root_teacher_id", "root_teacher_sha256")},
            "check_code_sha256": dict(sorted(code.items())), "probe_ids_sha256": probe_ids_sha256,
            "forward_rule": FORWARD_RULE["id"]}


def binding_sha256(b: dict) -> str:
    return sha256_bytes(canonical(b).encode())


def verify(adapter, teacher, ckpt: Path, kept: list[int], *, rec: dict, reference_config_sha256: str, ids, device,
           require_endpoints: bool = True, code: dict | None = None) -> dict:
    """The full check document of the init at ``ckpt`` (tensors, reload, forward), bound to ``rec``."""
    ids_sha = sha256_bytes(canonical(list(map(int, ids))).encode())
    b = binding(rec, ids_sha, code or code_identity())
    doc = {"schema": SCHEMA, "arm": rec["arm"], "binding": b, "binding_sha256": binding_sha256(b),
           "forward_rule": FORWARD_RULE}
    if [sha256_file(Path(ckpt) / n) for n in ("model.safetensors", "config.json")] != [b["weights_sha256"],
                                                                                        b["config_sha256"]]:
        raise DMSError(f"{ckpt} is not the recorded init (weights or config sha256)")
    doc["tensors"] = tensor_check(adapter, teacher, ckpt, kept, reference_config_sha256=reference_config_sha256,
                                  require_endpoints=require_endpoints)
    child = None
    try:
        doc["reload"], child = reload_check(adapter, teacher, ckpt, kept, device)
        doc["forward"] = forward_check(adapter, teacher, child, kept, ids, device)
    except Exception as exc:                                             # noqa: BLE001  (a failed check, never a pass)
        doc.setdefault("reload", {"ok": False})
        doc["forward"] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1500]}"}
        doc["error"] = doc["forward"]["error"]
    finally:
        del child
        _free(device)
    doc["ok"] = bool(doc["tensors"]["ok"] and doc["reload"].get("ok") is True and doc["forward"].get("ok") is True)
    return doc


def document_problems(doc: dict | None, rec: dict) -> list[str]:
    """Why ``doc`` is not a passed check of the record's artifact (empty when it is): its binding is re-derived from
    the record (with the code and probe the document names) and every part passed."""
    if not doc:
        return ["no check document"]
    b = doc.get("binding") or {}
    bad = []
    try:
        want = binding(rec, b.get("probe_ids_sha256"), b.get("check_code_sha256") or {})
    except (KeyError, TypeError) as exc:
        return [f"the record cannot bind a check: {exc}"]
    if b != want:
        bad.append(f"the check is bound to another artifact: {sorted(k for k in set(b) | set(want) if b.get(k) != want.get(k))}")
    if doc.get("binding_sha256") != binding_sha256(b):
        bad.append("the binding's sha256 is not its contents'")
    for part in ("tensors", "reload", "forward"):
        if (doc.get(part) or {}).get("ok") is not True:
            bad.append(f"the {part} check did not pass")
    if doc.get("ok") is not True:
        bad.append("the check document is not ok")
    return bad


def record_check_problems(rec: dict) -> list[str]:
    """Why the record does not carry a passed, bound check (``rec["checks"]``, written before its handoff)."""
    c = rec.get("checks") or {}
    if c.get("ok") is not True:
        return ["the init record carries no passed check"]
    b = c.get("binding") or {}
    try:
        want = binding(rec, b.get("probe_ids_sha256"), b.get("check_code_sha256") or {})
    except (KeyError, TypeError) as exc:
        return [f"the record cannot bind a check: {exc}"]
    bad = []
    if b != want:
        bad.append("the record's check is bound to another artifact")
    if c.get("binding_sha256") != binding_sha256(b):
        bad.append("the record's check binding sha256 is not its contents'")
    return bad


def write_doc(path: Path, doc: dict) -> str:
    tmp = Path(path).with_name("." + Path(path).name + ".partial")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(path)
    return sha256_file(path)
