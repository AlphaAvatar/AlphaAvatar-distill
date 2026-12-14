#!/usr/bin/env python3
"""The Stage 1 depth initialization baseline (maintainer decision 2026-12-08): resolve it, never copy it ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/baseline.py

The record is ``configs/stages/stage-1/depth_initialization_baseline.json`` (baseline_id ``stage1.depth.real_margin_v1``):
the real-margin layer selection (arm ``depth_margin_real``, R) -- its method and frozen inputs, its untrained 36 -> 16
init and R's trained unit at each seed. A new experiment cites the record's path and sha256 and reads it here:

* `resolve` -- the record, refused unless every binding still holds (`problems`): each bound file's sha256; the init
  record COMPLETE for R with the weights and artifact digest the record names and the registered number of kept
  layers; each seed's finals record and committed evidence naming the same final;
* `initialization` -- what a same-teacher 36 -> 16 experiment reuses: the init's identity, its kept layers (read from
  the init record, the selection run's own record) and the placement the record names; `init_location` -- where its
  weights are NOW (a verified relocation's retention record, else that placement; maintainer brief 2026-12-15: a
  protected model's place may change, its bytes and identity never);
* `comparator(seed)` -- R's unit at that training seed (seed-matched comparison); any other seed is refused.

Nothing here selects, trains, evaluates or moves anything.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

RECORD = "configs/stages/stage-1/depth_initialization_baseline.json"
SCHEMA = "aadistill.stage1.depth_initialization_baseline/v1"
ARM = "depth_margin_real"


class BaselineError(RuntimeError):
    pass


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _bindings(o, where: str = ""):
    """Every ``{"path", "sha256"}`` binding in the record, with where it sits."""
    if isinstance(o, dict):
        if set(o) >= {"path", "sha256"} and isinstance(o.get("path"), str):
            yield where, o
        for k, v in o.items():
            yield from _bindings(v, f"{where}.{k}" if where else k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _bindings(v, f"{where}[{i}]")


def load(root: Path = REPO) -> dict:
    return json.loads((Path(root) / RECORD).read_text())


def problems(doc: dict, root: Path = REPO) -> list[str]:
    root = Path(root)
    bad = []
    if doc.get("schema") != SCHEMA:
        bad.append(f"schema {doc.get('schema')!r} is not {SCHEMA}")
    if doc.get("authorizes") != "nothing":
        bad.append("the record must authorize nothing")
    from shared import artifact_location as AL
    for where, b in _bindings(doc):
        p = root / b["path"]
        if not p.is_file():
            bad.append(f"{where}: {b['path']} is missing")
        elif _sha(p) != b["sha256"]:
            #: a retention record (where a model is kept) may have moved on only by verified relocation steps: the
            #: model's identity is checked below; its place is not part of it (maintainer brief 2026-12-15)
            if not (where.endswith("finals_record") and AL.follows(root, b["path"], b["sha256"])["holds"]):
                bad.append(f"{where}: {b['path']} is not the bound bytes")
    ini = doc["initialization"]
    rec_p = root / ini["init_record"]["path"]
    if rec_p.is_file():
        rec = json.loads(rec_p.read_text())
        ck = rec.get("checkpoint") or {}
        if rec.get("status") != "COMPLETE" or rec.get("arm") != ARM:
            bad.append(f"the init record is not R's COMPLETE record ({rec.get('arm')}, {rec.get('status')})")
        if (ck.get("files_sha256") or {}).get("model.safetensors") != ini["model_safetensors_sha256"]:
            bad.append("the init record's weights are not the ones the baseline names")
        if ck.get("artifact_digest") != ini["artifact_digest"]:
            bad.append("the init record's artifact digest is not the one the baseline names")
        if len(ck.get("kept") or []) != int(ini["keep"]) or list(ck.get("kept") or []) != list(
                (rec.get("search") or {}).get("kept") or []):
            bad.append(f"the init record keeps {len(ck.get('kept') or [])} layers, the baseline {ini['keep']}, or its "
                       f"checkpoint and search disagree")
    for seed, s in doc["post_training_comparators"]["seeds"].items():
        unit = f"{ARM}-s{seed}"
        fr = root / s["finals_record"]["path"]
        if fr.is_file():
            prod = (json.loads(fr.read_text()).get("products") or {}).get(f"{unit}/final") or {}
            if (prod.get("files_sha256") or {}).get("model.safetensors") != s["final_sha256"]:
                bad.append(f"seed {seed}: the finals record does not name final {s['final_sha256'][:12]}")
            #: a place other than the record's only through a verified relocation SINCE the bound bytes (a chain of
            #: at least one step), from the place the record names
            fol = AL.follows(root, s["finals_record"]["path"], s["finals_record"]["sha256"])
            moved = bool(fol["holds"] and fol["chain"]) and (prod.get("relocated") or {}).get("from") == s["kept_on"]
            if prod.get("kept_on") != s["kept_on"] and not moved:
                bad.append(f"seed {seed}: the finals record keeps the final on {prod.get('kept_on')}, not {s['kept_on']}")
        ev = root / s["evidence_dir"] / "final.json"
        if not ev.is_file():
            bad.append(f"seed {seed}: no committed {s['evidence_dir']}/final.json")
        elif (json.loads(ev.read_text()).get("files_sha256") or {}).get("model.safetensors") != s["final_sha256"]:
            bad.append(f"seed {seed}: the committed evidence names another final")
    return bad


def resolve(root: Path = REPO) -> dict:
    doc = load(root)
    bad = problems(doc, root)
    if bad:
        raise BaselineError(f"{RECORD} does not hold: {bad[:4]}")
    return doc


#: where R's init is kept once relocated (its retention record; absent while it is only on the relay)
INIT_RETENTION = "logs/stages/stage-1/depth_margin_selection/storage/init_depth_margin_real.json"
INIT_PRODUCT = "depth_margin_real/init"


def init_location(root: Path = REPO) -> dict:
    """Where R's untrained init is NOW: its retention record's place when it has one (a verified relocation), else the
    relay prefix the baseline record names; the weights' sha256 is the baseline's either way."""
    from shared import artifact_location as AL
    doc = load(root)
    ini = doc["initialization"]
    p = Path(root) / INIT_RETENTION
    prod = (json.loads(p.read_text()).get("products") or {}).get(INIT_PRODUCT) if p.is_file() else None
    if prod and (prod.get("files_sha256") or {}).get("init/model.safetensors") == ini["model_safetensors_sha256"]:
        return {**AL.location(prod), "retention_record": INIT_RETENTION, "placement_at_record": ini["placement"]}
    return {"kept_on": "relay", **ini["placement"], "placement_at_record": ini["placement"]}


def initialization(root: Path = REPO) -> dict:
    """The untrained 36 -> 16 init a same-teacher experiment reuses, its kept layers read from the init record.
    ``placement`` is the record's (part of the identity experiments bound, e.g. V3-MSE's conditions); where the
    weights are NOW is `init_location`, never folded in here."""
    doc = resolve(root)
    ini = doc["initialization"]
    rec = json.loads((Path(root) / ini["init_record"]["path"]).read_text())
    return {"baseline_id": doc["baseline_id"], "teacher": ini["teacher"], "n_layers": ini["n_layers"],
            "keep": ini["keep"], "kept_layers": list(rec["checkpoint"]["kept"]),
            "model_safetensors_sha256": ini["model_safetensors_sha256"], "artifact_digest": ini["artifact_digest"],
            "init_record": ini["init_record"], "placement": ini["placement"]}


def comparator(seed: int | str, root: Path = REPO) -> dict:
    """R's trained unit at ``seed`` (seed-matched); refused for a seed R was not trained at."""
    doc = resolve(root)
    seeds = doc["post_training_comparators"]["seeds"]
    if str(seed) not in seeds:
        raise BaselineError(f"R has no unit at seed {seed}: seed-matched comparators exist for {sorted(seeds)}")
    from shared import artifact_location as AL
    c = seeds[str(seed)]
    prod = (json.loads((Path(root) / c["finals_record"]["path"]).read_text()).get("products") or {}).get(
        f"{ARM}-s{seed}/final") or {}
    #: the frozen record's place beside where the final is NOW (a verified relocation may have moved it)
    return {"baseline_id": doc["baseline_id"], "arm": ARM, "seed": int(seed), **c, "kept_on_at_record": c["kept_on"],
            "kept_on": prod.get("kept_on", c["kept_on"]), "location": AL.location(prod) if prod else None}


def main() -> int:
    doc = load()
    bad = problems(doc)
    print(json.dumps({"record": RECORD, "sha256": _sha(REPO / RECORD), "baseline_id": doc["baseline_id"],
                      "problems": bad}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
