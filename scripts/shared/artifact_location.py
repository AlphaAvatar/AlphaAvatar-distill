"""Where a retained model's bytes are NOW, separate from what the model IS (maintainer brief 2026-12-15).

A model's identity -- its weights' sha256, its config, its producer, its results -- never changes. Its place may: a
verified relocation (`scripts/maintenance/consolidation/relocate_dms_option_a.py`) moves it between the relay and the
dev box and rewrites its retention record (``products.<product>``: ``kept_on``, ``path`` / ``prefix``,
``relocated``). A frozen record that bound the retention record's OLDER bytes (a baseline record, a design) keeps
holding when, and only when, every rewrite since those bytes is a recorded step of a verified relocation:
``retention_transitions`` in a relocation record (before sha256 -> after sha256), the object's download re-hashed and
read back (``fetched.readable.ok``) and, for the relay copy's removal, the local copy re-hashed after it
(``removal.recheck.local_sha256_match``). Nothing here moves or reads weights.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

#: where relocation records live (the maintenance decision's own, and each experiment's storage/)
RELOCATION_GLOBS = ("logs/maintenance/storage/relocation_*.json", "logs/stages/*/*/storage/relocation*.json")


def _sha(p: Path) -> str | None:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else None


def verified_steps(root: Path, path: str) -> list[dict]:
    """Every verified retention-record rewrite of ``path`` the relocation records hold."""
    out = []
    for g in RELOCATION_GLOBS:
        for rec in sorted(Path(root).glob(g)):
            try:
                doc = json.loads(rec.read_text())
            except ValueError:
                continue
            for name, obj in (doc.get("objects") or {}).items():
                fetched_ok = ((obj.get("fetched") or {}).get("readable") or {}).get("ok") is True
                recheck_ok = (((obj.get("removal") or {}).get("recheck") or {}).get("local_sha256_match") is True)
                for t in obj.get("retention_transitions") or []:
                    if t.get("path") != path:
                        continue
                    ok = fetched_ok and (t.get("step") != "retire" or recheck_ok)
                    out.append({**t, "record": str(rec.relative_to(root)), "object": name, "verified": ok})
    return out


def follows(root: Path, path: str, bound_sha256: str) -> dict:
    """Whether the retention record at ``path`` is the bytes ``bound_sha256`` or reached them by verified relocation
    steps only: ``{"holds", "current_sha256", "chain"}``."""
    cur = _sha(Path(root) / path)
    if cur == bound_sha256:
        return {"holds": True, "current_sha256": cur, "chain": []}
    steps = [s for s in verified_steps(root, path) if s["verified"]]
    chain, at, seen = [], bound_sha256, set()
    while at != cur and at not in seen:
        seen.add(at)
        nxt = [s for s in steps if s.get("before_sha256") == at]
        if len(nxt) != 1:
            return {"holds": False, "current_sha256": cur, "chain": chain,
                    "why": f"no single verified relocation step from {str(at)[:12]}"}
        chain.append({k: nxt[0].get(k) for k in ("step", "before_sha256", "after_sha256", "record", "object", "utc")})
        at = nxt[0]["after_sha256"]
    return {"holds": at == cur, "current_sha256": cur, "chain": chain}


def pinned_record_holds(root: Path, path: str, bound_sha256: str, product: str, files_sha256: dict,
                        prefix: str | None = None) -> dict:
    """A frozen pin of a RETENTION record (``path`` at ``bound_sha256``) against the record now (maintainer brief
    2026-12-19: a frozen model identity stays compatible with a verified change of place). It holds when the record is
    the pinned bytes; otherwise only when all of these hold:

    - every rewrite since the pinned bytes is a verified relocation step (`follows`);
    - each step's relocation object recorded THIS model, with ``files_sha256`` the sealed files;
    - the record still names the same model: ``product``'s ``files_sha256`` are the sealed ones, at the relay
      ``prefix`` it was put at;
    - its place is the relocation's: kept on the dev box, moved there from the relay, its copy read back.

    The hashes are never skipped and no old place is assumed to exist. Returns ``{"holds", "current_sha256",
    "chain", "why"}``."""
    fol = follows(root, path, bound_sha256)
    out = {"holds": False, "current_sha256": fol["current_sha256"], "chain": fol["chain"], "why": None}
    if fol["current_sha256"] is None:
        out["why"] = f"{path} is not here"
        return out
    if fol["current_sha256"] == bound_sha256:
        out["holds"] = True
        return out
    if not fol["holds"] or not fol["chain"]:
        out["why"] = fol.get("why") or "the record moved on from the pinned bytes by no verified relocation step"
        return out
    bad = []
    for s in fol["chain"]:
        obj = ((json.loads((Path(root) / s["record"]).read_text()).get("objects") or {}).get(s["object"]) or {})
        if obj.get("files_sha256") != files_sha256:
            bad.append(f"the {s['step']} step ({s['record']} :: {s['object']}) relocated other files than the sealed "
                       "ones")
    prod = (json.loads((Path(root) / path).read_text()).get("products") or {}).get(product) or {}
    if prod.get("files_sha256") != files_sha256:
        bad.append(f"{product} names other files than the sealed ones")
    if prefix is not None and prod.get("prefix") != prefix:
        bad.append(f"{product} names relay prefix {prod.get('prefix')}, not the sealed {prefix}")
    if prod.get("kept_on") != "dev_box" or (prod.get("relocated") or {}).get("from") != "relay":
        bad.append(f"{product} is kept on {prod.get('kept_on')!r}, not on the dev box by a relocation from the relay")
    if not (prod.get("readable") or {}).get("ok"):
        bad.append(f"{product}'s dev-box copy did not read back")
    out.update(holds=not bad, why="; ".join(bad) or None)
    return out


def location(product: dict) -> dict:
    """A retention record's product entry as a place: the relay prefix while it is kept there, the dev-box path once
    relocated (with how it got there); the identity (files' sha256) unchanged either way."""
    kept = product.get("kept_on")
    out = {"kept_on": kept, "files_sha256": product.get("files_sha256")}
    if kept == "relay":
        out.update(relay=product.get("relay"), prefix=product.get("prefix"))
    else:
        out.update(path=product.get("path"), relocated=product.get("relocated"),
                   to_a_pod="re-upload to the relay before a paid pod needs it (relay.put of these files, verified by a "
                            "fresh download), then stage it as any relay input")
    return out
