"""The teacher a depth_margin_selection session actually reads, checked by its bytes before anything uses it.

`check(path)` re-hashes the snapshot a pod staged: every weight shard against the pinned identity
(`teacher_modes.full_search.verify_root`, the registered rule), and the config, generation config and tokenizer files
against the identity's own ``files_sha256``; the root id and shard-set hash must be the design's. Nothing is taken
from a path's name or from the design alone: the record a session writes is what it hashed.
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_margin_selection.common import DMSError, design, sha256_file

CHECKED_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt")


def identity_doc() -> dict:
    from stages.teacher_modes import full_search as FS
    return json.loads(FS.TEACHER.read_text())


def check(path: str | Path) -> dict:
    from stages.teacher_modes import full_search as FS
    d = design()
    ident = identity_doc()
    if (ident["model"], ident["revision"]) != (d["teacher"]["model"], d["teacher"]["revision"]):
        raise DMSError("the registered teacher identity is not the design's teacher")
    root = FS.verify_root(Path(path), ident)
    if (root["root_teacher_id"], root["root_teacher_sha256"]) != (d["teacher"]["root_teacher_id"],
                                                                  d["teacher"]["root_teacher_sha256"]):
        raise DMSError("the staged weights are not the design's root teacher")
    files, bad = {}, []
    for n in CHECKED_FILES:
        f = Path(path) / n
        want = ident["files_sha256"].get(n)
        got = sha256_file(f) if f.is_file() else None
        files[n] = got
        if want is None or got != want:
            bad.append(f"{n}: {str(got)[:12]} vs the pinned {str(want)[:12]}")
    if bad:
        raise DMSError("the staged teacher's files are not the pinned ones: " + "; ".join(bad))
    return {**root, "path": str(path), "files_sha256": files, "identity_file_sha256": sha256_file(FS.TEACHER)}


def snapshot() -> Path:
    from shared.pod.teacher_cache import local_snapshot
    d = design()
    return Path(local_snapshot(d["teacher"]["model"], d["teacher"]["revision"]))


def load(device: str, path: str | Path | None = None):
    """The checked teacher in bf16 with SDPA attention, no KV cache, frozen; its identity record."""
    import torch
    from transformers import Qwen3ForCausalLM
    p = Path(path) if path else snapshot()
    rec = check(p)
    model = Qwen3ForCausalLM.from_pretrained(str(p), dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model = model.to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    if model.config._attn_implementation != "sdpa":
        raise DMSError(f"the teacher loaded with {model.config._attn_implementation!r} attention, not sdpa")
    rec["loaded"] = {"dtype": "bfloat16", "attention": "sdpa", "device": str(device),
                     "num_parameters": int(sum(q.numel() for q in model.parameters()))}
    return model, rec
