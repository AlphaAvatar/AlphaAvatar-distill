"""R-FL's inherited rounds: the rounds of R's real-margin journal that the endpoint-protected search would run
identically, imported ONCE into R-FL's own journal (maintainer 2026-12-14; $0 on the dev box, checked again on the pod).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/inherit.py [--write]

R-FL is R's search (`search.run`, objective ``real``: delete the block with the smallest signed
``J(S) - J(S without l)``, re-scored on the current model every round) with ONE change: the first and the last
teacher block are not candidates (``protect``). A round of R whose state (the blocks removed before it) R-FL also
reaches scores every candidate R-FL would score, by the same scorer on the same data and teacher, so R-FL's table is
R's table without the protected blocks and its choice that table's minimum (ties to the lower index). That holds up to
and including the first round whose minimum differs from R's choice -- the FORK -- after which the two searches stand
in different states and no recorded score of R's is used again.

This module never resumes R's search and never takes R's identity:

* ``derive`` -- from R's committed journal (its sha256 the one R's init record names, its identity hash recomputed):
  every reused round filtered and re-decided, stopped at the fork, each score checked against R's ``J_current -
  J_after[l]``; written as an import record (``fl/inherited_rounds_real_fl.json``) with the transformation and the
  checks.
* ``code_equivalence`` -- every file R's identity binds compared with the commit R's session ran (``f012e176``, its
  bytes the identity's) and with this tree; a changed file passes only when no changed top-level definition is one a
  score depends on (`SCORING`): the scorer that writes R-FL's new rounds is the one that wrote the inherited ones.
* ``seed_journal`` (on the pod) -- R-FL's own journal, under R-FL's identity (which names the protection and the
  import record's sha256), holding the imported rounds; refused unless the pod's execution terms, data and teacher
  are R's. `search.run` then replays them through the greedy rule's check under the protection and re-scores the fork
  round's choice on R's state: it must reproduce the inherited score bit for bit before round 14 is scored.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import REPO, DMSError, canonical, rel, sha256_bytes, sha256_file  # noqa: E402

SCHEMA = "aadistill.stage1.depth_margin_selection.inherited_rounds/v1"
LOGS = REPO / "logs/stages/stage-1/depth_margin_selection"
IMPORT = LOGS / "fl/inherited_rounds_real_fl.json"
R_INIT_RECORD = LOGS / "inits/depth_margin_real/init_record.json"
#: R's selection session (its journal is committed under its evidence; the init record names its sha256)
SOURCE_RUN = "dms_select_20261203_183219"
SOURCE_JOURNAL = LOGS / f"runs/{SOURCE_RUN}/evidence/journals/journal_real.json"
#: what R's searches were computed by: the session's provenance commit (its files are the identity's bytes, checked)
SOURCE_COMMIT_FIELD = "provenance_commit"
#: top-level definitions a recorded score depends on, per file; any other changed definition is recorded, not refused
SCORING = {
    "scripts/stages/stage-1/depth_margin_selection/search.py": ("MarginScorer",),
    "scripts/stages/stage-1/depth_margin_selection/inits.py": ("build",),
    "scripts/stages/stage-1/depth_margin_selection/driver.py": ("identity_terms",),
}
#: files any of whose changes refuses (the scoring path end to end): every bound file not in SCORING
EXECUTION_KEYS = ("torch", "transformers", "dtype", "attention", "device", "python", "head_chunk", "max_length",
                  "grad_checkpoint", "keep")


def _read(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def source(root: Path = REPO) -> dict:
    """R's journal as R's init record names it: the committed copy, its sha256 and its identity hash recomputed."""
    from stages.depth_margin_selection import search as S
    root = Path(root)
    rec = _read(root / rel(R_INIT_RECORD))
    jp = root / rel(SOURCE_JOURNAL)
    sha = sha256_file(jp)
    if sha != rec["search"]["journal_sha256"]:
        raise DMSError(f"{rel(SOURCE_JOURNAL)} is {sha[:12]}, not the journal R's init record names "
                       f"({rec['search']['journal_sha256'][:12]})")
    doc = _read(jp)
    ident = doc["identity"]
    body = {k: v for k, v in ident.items() if k != "identity_sha256"}
    again = S.identity(body.pop("objective"), body)["identity_sha256"]
    if again != ident["identity_sha256"] or again != rec["search"]["identity_sha256"]:
        raise DMSError("R's journal identity does not recompute to the hash it and R's init record carry")
    if doc.get("schema") != S.JOURNAL_SCHEMA or ident.get("objective") != "real":
        raise DMSError("the source is not a real-margin journal of this experiment")
    auth = _read(root / rel(LOGS / f"runs/{SOURCE_RUN}/governance/authorization.json"))
    return {"journal": doc, "path": rel(SOURCE_JOURNAL), "sha256": sha, "identity_sha256": again,
            "init_record": {"path": rel(R_INIT_RECORD), "sha256": sha256_file(root / rel(R_INIT_RECORD))},
            "commit": auth[SOURCE_COMMIT_FIELD], "run": SOURCE_RUN}


def derive(rounds: list[dict], n_layers: int, protect) -> dict:
    """The reused rounds: each source round's table without the protected blocks, its minimum (ties to the lower
    index) the choice; reused while the state is R's, stopped at (and including) the first round whose choice
    differs from R's. Each kept score is checked against the round's own ``J_current - J_after``."""
    from aadistill.initialization.statistics.contribution import resumed_round_problems
    protect = sorted({int(i) for i in protect})
    src_bad = resumed_round_problems([x["record"] for x in rounds], n_layers)
    if src_bad:
        raise DMSError(f"the source rounds are not greedy rounds: {src_bad[:3]}")
    removed: list[int] = []
    out, fork = [], None
    for k, x in enumerate(rounds):
        rec, ex = x["record"], x.get("extra") or {}
        if [int(v) for v in rec["removed_before"]] != removed:
            raise DMSError(f"source round {k} stands in another state than the protected search")
        j_cur, j_after = ex.get("J_current"), ex.get("J_after") or {}
        for t in rec["table"]:
            c = int(t["candidate"])
            if j_cur is None or str(c) not in j_after or float(j_cur) - float(j_after[str(c)]) != float(t["score"]):
                raise DMSError(f"source round {k}: candidate {c}'s score is not J_current - J_after")
        table = [{"candidate": int(t["candidate"]), "score": float(t["score"])} for t in rec["table"]
                 if int(t["candidate"]) not in protect]
        dropped = [int(t["candidate"]) for t in rec["table"] if int(t["candidate"]) in protect]
        best = min(table, key=lambda t: (t["score"], t["candidate"]))
        same = best["candidate"] == int(rec["chosen"])
        out.append({"utc": x.get("utc"), "seconds": x.get("seconds"),
                    "record": {"round": k, "removed_before": list(removed), "chosen": best["candidate"],
                               "chosen_score": best["score"], "n_candidates": len(table), "table": table},
                    "extra": {"J_current": j_cur,
                              "J_after": {c: v for c, v in j_after.items() if int(c) not in protect},
                              "imported": {"source_round": k, "source_chosen": int(rec["chosen"]),
                                           "source_chosen_score": float(rec["chosen_score"]),
                                           "dropped_candidates": dropped, "same_choice": same}}})
        removed.append(best["candidate"])
        if not same:
            fork = k
            break
    bad = resumed_round_problems([x["record"] for x in out], n_layers, protect=protect)
    if bad:
        raise DMSError(f"the derived rounds are not greedy rounds under the protection: {bad[:3]}")
    gaps = []
    for x in out:
        s = sorted(t["score"] for t in x["record"]["table"])
        gaps.append(s[1] - s[0] if len(s) > 1 else None)
    return {"rounds": out, "fork_round": fork, "removed": removed, "protect": protect, "n_layers": int(n_layers),
            "margin_to_next": gaps,
            "evaluations_reused": sum(x["record"]["n_candidates"] for x in out)}


def _definitions(text: str) -> dict[str, str]:
    """Top-level definitions (functions, classes, assignments) and the module docstring, by name, as AST dumps."""
    tree = ast.parse(text)
    out = {}
    if ast.get_docstring(tree) is not None:
        out["__doc__"] = ast.get_docstring(tree)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.dump(node, include_attributes=False)
    return out


def _at(commit: str, path: str, root: Path) -> bytes:
    return subprocess.run(["git", "-C", str(root), "show", f"{commit}:{path}"], capture_output=True,
                          check=True).stdout


def code_equivalence(code: dict[str, str], commit: str, root: Path = REPO, extra: tuple[str, ...] = ()) -> dict:
    """Every file the source identity binds: its bytes at ``commit`` (must be the identity's), and this tree's; a
    changed file lists its changed top-level definitions and passes only when none is a scoring one (`SCORING`) and
    the file has a scoring list at all. ``extra`` files are compared too and listed (never in the identity)."""
    root = Path(root)
    files, bad = {}, []
    for p, want in sorted(code.items()):
        then = _at(commit, p, root)
        if sha256_bytes(then) != want:
            raise DMSError(f"{p} at {commit[:8]} is not the bytes the source identity binds")
        now = (root / p).read_bytes()
        entry = {"source_sha256": want, "current_sha256": sha256_bytes(now), "unchanged": now == then}
        if not entry["unchanged"]:
            a, b = _definitions(then.decode()), _definitions(now.decode())
            changed = sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))
            scoring = SCORING.get(p)
            entry["changed_definitions"] = changed
            if scoring is None:
                bad.append(f"{p}: changed, and every definition in it is on the scoring path")
            elif set(changed) & set(scoring):
                bad.append(f"{p}: changed scoring definitions {sorted(set(changed) & set(scoring))}")
            entry["scoring_definitions_unchanged"] = list(scoring or ())
        files[p] = entry
    return {"commit": commit, "files": files, "problems": bad,
            "rule": "the source commit's bytes are the identity's; a changed file passes only when its changed top-level "
                    "definitions avoid the ones a score depends on (inherit.SCORING); the pod re-scores the fork "
                    "round's choice and must reproduce it bit for bit"}


def import_doc(root: Path = REPO, protect=None) -> dict:
    """The import record: R's journal (sha256, identity), the protection, the reused rounds and every check."""
    from stages.depth_margin_selection.common import design
    from aadistill.initialization.planning.depth_selection import endpoint_layers
    src = source(root)
    doc = src["journal"]
    n = len(doc["rounds"][0]["record"]["table"])
    prot = sorted(protect if protect is not None else endpoint_layers(n))
    got = derive(doc["rounds"], n, prot)
    eq = code_equivalence(doc["identity"]["code"], src["commit"], root)
    if eq["problems"]:
        raise DMSError(f"the scoring code is not R's: {eq['problems']}")
    keep = int(design()["selection"]["keep"])
    total = sum(n - len(prot) - r for r in range(n - keep))
    return {"schema": SCHEMA, "status": "DERIVED",
            "source": {k: src[k] for k in ("path", "sha256", "identity_sha256", "init_record", "commit", "run")},
            "source_identity": doc["identity"],
            "protect": prot, "n_layers": n, "keep": keep,
            "fork_round": got["fork_round"], "rounds": got["rounds"], "removed_before_fork_and_at_it": got["removed"],
            "margin_to_next": got["margin_to_next"],
            "evaluations": {"full_protected_search": total, "reused": got["evaluations_reused"],
                            "remaining": total - got["evaluations_reused"]},
            "code_equivalence": eq,
            "execution_required": {k: doc["identity"]["execution"][k] for k in EXECUTION_KEYS},
            "transformation": "each reused source round: its table without the protected blocks, its choice that "
                              "table's minimum (ties to the lower index), J_after without the protected blocks; "
                              "reused while R's state is the protected search's, the first round whose choice differs "
                              "included (the fork) and no source score after it",
            "not": "never a resume of R's search, never R's identity: R-FL's journal has its own identity, which names "
                   "this record's sha256 and the protection"}


def identity_terms(terms: dict, imp: dict, import_sha256: str) -> dict:
    """R-FL's identity terms: the pod's terms (data, teacher, code, execution) plus the protection and the import."""
    return {**terms, "protect": list(imp["protect"]),
            "inherits": {"import_record_sha256": import_sha256, "source_identity_sha256": imp["source"]["identity_sha256"],
                         "source_journal_sha256": imp["source"]["sha256"], "rounds": len(imp["rounds"]),
                         "fork_round": imp["fork_round"]}}


def seed_problems(terms: dict, imp: dict) -> list[str]:
    """Why the pod may not import R's rounds (empty when it may): its execution, data and teacher terms are R's."""
    src = imp["source_identity"]
    bad = [f"execution.{k}: {terms['execution'].get(k)!r} here, {v!r} for R" for k, v in imp["execution_required"].items()
           if terms["execution"].get(k) != v]
    for part in ("data", "teacher"):
        if terms.get(part) != src.get(part):
            bad.append(f"the {part} terms are not R's")
    return bad


def seed_journal(journal: Path, ident: dict, imp: dict) -> str:
    """R-FL's journal holding the imported rounds under R-FL's identity, unless one of this identity exists already
    (a takeover keeps its own rounds: `search.read_journal` refuses any other identity)."""
    from stages.depth_margin_selection import search as S
    if Path(journal).is_file():
        S.read_journal(journal, ident)
        return "kept"
    S.write_journal(journal, ident, imp["rounds"], {"resume_anchor": None,
                                                     "imported": {"from": imp["source"], "rounds": len(imp["rounds"]),
                                                                  "fork_round": imp["fork_round"]}})
    return "seeded"


def write(root: Path = REPO) -> Path:
    doc = import_doc(root)
    p = Path(root) / rel(IMPORT)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1) + "\n")
    return p


def problems(root: Path = REPO) -> list[str]:
    """Why the committed import record is not this tree's derivation (empty when it is)."""
    p = Path(root) / rel(IMPORT)
    if not p.is_file():
        return [f"no {rel(IMPORT)}"]
    have, want = _read(p), import_doc(root)
    diff = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
    return [f"{rel(IMPORT)} differs from the derivation in {diff}"] if diff else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = import_doc()
    if a.write:
        write()
    print(json.dumps({"fork_round": doc["fork_round"], "rounds": len(doc["rounds"]),
                      "chosen": [x["record"]["chosen"] for x in doc["rounds"]], "evaluations": doc["evaluations"],
                      "code_problems": doc["code_equivalence"]["problems"],
                      "changed": {p: e.get("changed_definitions") for p, e in doc["code_equivalence"]["files"].items()
                                  if not e["unchanged"]}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
