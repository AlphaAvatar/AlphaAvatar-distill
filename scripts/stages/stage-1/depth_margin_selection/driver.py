"""The formal selection session's driver (pod, after review): both greedy searches and both initializations.

    PYTHONPATH=src:scripts python scripts/stages/stage-1/depth_margin_selection/driver.py \\
        --teacher <dir> --generated <generated.jsonl> --out <dir> [--objective grad|real ...]

1. Load the teacher (bf16, SDPA, no KV cache) and check its identity against the design.
2. Materialize D's rows with every valid pair (`rows.materialize`): packing identity and counts must be D's.
3. For each objective: the greedy search to ``keep`` blocks, journaled per round (`search.run`); a restart resumes
   from the journal of the same identity.
4. For each finished search: the initialization holding exactly the kept teacher blocks, in order, verbatim
   (`frozen_mapping.keep_blocks`), saved, hashed and recorded at once.

Nothing here trains, evaluates or touches eval-set-1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import (REPO, DMSError, design, rel, sha256_bytes,  # noqa: E402
                                                  sha256_file)

CODE = ("src/aadistill/initialization/statistics/response_margin.py",
        "src/aadistill/initialization/statistics/contribution.py",
        "scripts/stages/stage-1/depth_margin_selection/rows.py",
        "scripts/stages/stage-1/depth_margin_selection/search.py",
        "scripts/stages/stage-1/depth_margin_selection/pairs.py")


def search_terms(generated_sha: str | None, pack: dict, d: dict) -> dict:
    """The scientific identity every journal round is bound to (the objective is added per search)."""
    sel = d["selection"]
    return {"pairs_sha256": sha256_file(REPO / d["data"]["pairs"]["path"]), "generated_sha256": generated_sha,
            "items_sha256": d["calibration"]["items_sha256"], "packing_identity": pack["packing_identity"],
            "teacher": d["teacher"]["root_teacher_id"], "keep": int(sel["keep"]),
            "accept_adjudication": bool(sel["accept_adjudication"]), "chunk": int(sel["head_chunk"]),
            "code": {p: sha256_file(REPO / p) for p in CODE}}


def build_init(adapter, teacher, kept: list[int], out: Path, seed: int) -> dict:
    """The child holding exactly ``kept`` teacher blocks; its files' sha256 and parameter count."""
    from aadistill.initialization.planning.frozen_mapping import keep_blocks
    out.mkdir(parents=True, exist_ok=True)
    child = keep_blocks(adapter, teacher, kept, seed=seed)
    model = getattr(child, "model", child)
    model.save_pretrained(str(out), safe_serialization=True)
    files = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    return {"kept": kept, "files_sha256": files, "num_parameters": int(sum(p.numel() for p in model.parameters()))}


def main(argv=None) -> int:
    import torch
    from transformers import AutoModelForCausalLM

    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection import search as S
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--generated", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objective", action="append", choices=S.OBJECTIVES)
    a = ap.parse_args(argv)
    d = design()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    register_builtin_adapters()
    adapter = get_adapter("qwen3")
    model = AutoModelForCausalLM.from_pretrained(a.teacher, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model = model.to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gen = None
    gen_sha = None
    if a.generated:
        gen_sha = sha256_file(Path(a.generated))
        gen = {r["item_id"]: r for r in (json.loads(x) for x in Path(a.generated).open())}
    items, specs, coef, w, summary = R.materialize(accept_adjudication=bool(d["selection"]["accept_adjudication"]),
                                                   generated=gen)
    (out / "materialization.json").write_text(json.dumps(summary, indent=1) + "\n")
    scorer = S.MarginScorer(adapter, model, specs, coef, chunk=int(d["selection"]["head_chunk"]))
    terms = search_terms(gen_sha, summary["packing"], d)
    results = {}
    for objective in a.objective or list(S.OBJECTIVES):
        ident = S.identity(objective, terms)
        res = S.run(scorer, objective, out / f"journal_{objective}.json", ident, keep=int(d["selection"]["keep"]))
        arm = d["selection"]["arms_by_objective"][objective]
        init = build_init(adapter, model, res["kept"], out / "init" / arm, seed=int(d["selection"]["init_seed"]))
        rec = {"schema": "aadistill.stage1.depth_margin_selection.init/v1", "status": "COMPLETE", "arm": arm,
               "search": {**res, "identity_sha256": ident["identity_sha256"]}, "checkpoint": init,
               "teacher": d["teacher"]["root_teacher_id"], "authorizes": "nothing"}
        (out / f"init_record_{arm}.json").write_text(json.dumps(rec, indent=1) + "\n")
        results[objective] = {"arm": arm, "kept": res["kept"], "removal_order": res["removal_order"]}
    (out / "selection.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
