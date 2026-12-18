#!/usr/bin/env python3
"""DMR1 variant 2: each loop arm's execution schedule, recurrent config and recurrent init record ($0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/schedule.py \\
        {schedule [--base KEPT|SPLIT] | config [--base KEPT|SPLIT] [--write] | init-record --arm <loop arm> [--write]}

Each loop arm executes the blocks of the base the design FIXES for it (``arms.<arm>.base``), block j once per teacher
layer of its span S_j, consecutively (`recurrent_depth.schedule_from_spans`); a base's spans come from the real
mapping, never from a number typed here:

* ``KEPT`` (V2-D, ``depth_loop_kept``): SOB1's 16 kept blocks; S_j = kept block j and the removed run after it
  (variant 1's `merge.all_spans` over SOB1's committed selection). Base config: ``base_config.json``.
* ``SPLIT`` (V2-M since 2026-11-29, ``depth_loop_split``): v1-new's 18 blocks (`split.groups`: SOB1's selection,
  runs of at least `split.json :: separate_run_min` removed layers their own block after the unchanged kept layer,
  the shorter runs merged into their kept layer as in variant 1): a kept layer whose run split off runs once, the
  run's own block once per removed layer of the run, every other block once per teacher layer of its span. Base
  config: v1-new's ``split_config.json`` (the file its build saves).
* ``MERGED`` (V2-M until 2026-11-29, superseded): V1's 16 alpha-merged blocks on the KEPT schedule. No arm uses it;
  its record (``inits/MERGED``) and its arm's plan stay as written (design ``superseded_2026_11_29``).

* ``schedule`` -- a base's schedule from its mapping, checked against the design's copy (``schedules.<base>``).
* ``config`` -- a base's recurrent config (``schedules.<base>.config``): its base config through
  `recurrent_depth.recurrent_config_from`. ``--write`` writes it; without, it checks the committed file.
* ``init-record`` -- the recurrent init record of one loop arm over its fixed base, written to
  ``inits/<base>/init_record.json``: the base's weights and relay copy, the recurrent config, the schedule. Its
  identity is its weights AND its config (``checkpoint.artifact_digest``, `execution_digest`).

`init_record_problems` is what `stages.depth_merge.plan` asks before deriving a loop arm's units: the arm's fixed
base, that base's weights and verified relay copy, the base's committed recurrent config, its mapping's schedule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import common as DC  # noqa: E402

SCHEMA = "aadistill.stage1.depth_recurrence.init_record/v2"
BASE_CONFIG = REPO / "configs/stages/stage-1/depth_recurrence/base_config.json"
RECURRENT_CONFIG = DC.RECURRENT_CONFIG
INITS = DC.RECURRENCE_LOGS / "inits"
PATHS = ("KEPT", "MERGED", "SPLIT", "REAL", "RFL", "UFL", "UFLM", "RFLN", "UFLN")
#: the base whose schedule and config a path executes (MERGED, superseded, ran V1's blocks on the KEPT schedule);
#: REAL (V3-MSE-R, 2026-12-11) is R's 16 kept blocks, its schedule in V3-MSE-R's own training design
SCHEDULE_OF = {"KEPT": "KEPT", "MERGED": "KEPT", "SPLIT": "SPLIT", "REAL": "REAL", "RFL": "RFL", "UFL": "UFL",
               "UFLM": "UFL", "RFLN": "RFLN", "UFLN": "UFLN"}
#: RFL and UFL (2026-12-14): the R-FL and U-FL-16 inits (depth_margin_selection's endpoint-preserving selection),
#: each executed by its V3 arm; every derivation of theirs is `v3_mse_fl`'s, as REAL's is `v3_mse_training`'s
FL_BASES = ("RFL", "UFL")
#: UFLM (U-FL-Merge, 2026-12-17): the aligned equal-weight merge of U-FL's spans, executed on U-FL's schedule and
#: recurrent config; every derivation of its record is `ufl_merge`'s
MERGE_BASES = ("UFLM",)
#: RFLN and UFLN (FL-Next, 2026-12-18): R-FL's and U-FL's kept layers and untrained weights, each deleted logical
#: position filled by the NEXT kept layer's block -- schedules of their own; every derivation is `fl_next`'s
NEXT_BASES = ("RFLN", "UFLN")


def design_for(base: str) -> dict:
    """The design that holds a base's schedule: V3-MSE-R's training design for REAL, the FL design for RFL and UFL,
    DMR1-R's for the others."""
    if SCHEDULE_OF.get(base) in FL_BASES:
        return DC.read_json(DC.V3_MSE_FL_DESIGN)
    if SCHEDULE_OF.get(base) in NEXT_BASES:
        return DC.read_json(DC.FL_NEXT_DESIGN)
    return DC.read_json(DC.V3_MSE_DESIGN) if SCHEDULE_OF.get(base) == "REAL" else DC.recurrence_design()


class ScheduleError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def rel(p: Path, root: Path = REPO) -> str:
    return str(Path(p).resolve().relative_to(Path(root).resolve()))


# ---- the schedule and the config ----------------------------------------------------------------------------------

def spans_of(base: str) -> list[tuple[int, ...]]:
    """A base's spans from its real mapping (module docstring)."""
    if SCHEDULE_OF.get(base) == "KEPT":
        from stages.depth_merge import merge as M
        return [tuple(s) for s in M.all_spans()]
    if base == "SPLIT":
        from stages.depth_merge import split as SPLIT
        return [tuple(g["layers"]) for g in SPLIT.groups()]
    if base == "REAL":
        from stages.depth_recurrence import v3_mse as V3
        return [tuple(s) for s in V3.schedule()["spans"]]
    if base in NEXT_BASES:
        from stages.depth_recurrence import fl_next as FN
        return [tuple(s) for s in FN.schedule(FN.BASES[base])["spans"]]
    if base in FL_BASES:
        from stages.depth_recurrence import v3_mse_fl as FL
        sch = FL.schedule(FL.BASES[base])
        if sch is None:
            raise ScheduleError(f"the {base} base has no mapping yet ({FL.PENDING})")
        return [tuple(s) for s in sch["spans"]]
    raise ScheduleError(f"{base!r} is not one of {PATHS}")


def schedule(d: dict | None = None, base: str = "KEPT") -> dict:
    """A base's schedule from its mapping, checked against the design's copy (``schedules.<base>``)."""
    from aadistill.initialization.adapters.recurrent_depth import schedule_from_spans
    d = d or design_for(base)
    key = SCHEDULE_OF[base]
    spans = spans_of(key)
    got = schedule_from_spans(spans)
    want = d["schedules"][key]
    if (got["layer_to_block"] != want["layer_to_block"] or got["root_layer_of_layer"] != want["root_layer_of_layer"]
            or [list(s) for s in spans] != want["spans"]):
        raise ScheduleError(f"the {key} mapping's schedule is not the design's")
    return {**got, "spans": [list(s) for s in spans], "n_logical_layers": len(got["layer_to_block"]),
            "n_parameter_blocks": len(spans)}


def base_config_of(base: str, d: dict | None = None) -> tuple[Path, str]:
    """(the base config file a path's recurrent config is derived from, the sha256 the design pins for it)."""
    d = d or design_for(base)
    sch = d["schedules"][SCHEDULE_OF[base]]
    return REPO / sch["base_config"]["path"], sch["base_config"]["sha256"]


def recurrent_config_of(base: str, d: dict | None = None) -> Path:
    return REPO / (d or design_for(base))["schedules"][SCHEDULE_OF[base]]["config"]["path"]


def config_text(base_text: str | None = None, base: str = "KEPT") -> str:
    """A base's recurrent config's exact text: its base config through `recurrent_config_from`, two-space JSON +
    newline."""
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from
    d = design_for(base)
    path, want = base_config_of(base, d)
    base_text = path.read_text() if base_text is None else base_text
    if hashlib.sha256(base_text.encode()).hexdigest() != want:
        raise ScheduleError(f"{rel(path)} is not the {SCHEDULE_OF[base]} base's config file")
    cfg = recurrent_config_from(json.loads(base_text), schedule(d, base)["layer_to_block"])
    return json.dumps(cfg, indent=2, sort_keys=True) + "\n"


def config_problems(base: str = "KEPT") -> list[str]:
    p = recurrent_config_of(base)
    if not p.is_file():
        return [f"{rel(p)} is not written"]
    return [] if p.read_text() == config_text(base=base) else [f"{rel(p)} is not the derivation"]


def execution_digest(weights_sha256: str, config_sha256: str) -> str:
    """A recurrent initialization's identity: its weights AND its config (the schedule is in the config)."""
    return hashlib.sha256(json.dumps({"config_json_sha256": config_sha256, "model_safetensors_sha256": weights_sha256},
                                     sort_keys=True).encode()).hexdigest()


# ---- each arm's fixed base -----------------------------------------------------------------------------------------

def loop_arms(d: dict | None = None) -> tuple[str, ...]:
    """The design's loop arms that have a fixed base this round (``arms.<arm>.base``)."""
    d = d or DC.recurrence_design()
    return tuple(a for a, v in d["arms"].items() if v.get("base") in PATHS)


def base_of(arm: str, d: dict | None = None) -> str:
    """The base the design fixes for ``arm`` (KEPT, SPLIT, REAL); refused for an arm without one. Without ``d``, the
    arm's own design (`depth_merge.common.ARMS`): DMR1-R's for V2, V3-MSE-R's for depth_loop_real_mse."""
    d = d or (DC.design_of(arm) if arm in DC.ARMS else DC.recurrence_design())
    b = (d["arms"].get(arm) or {}).get("base")
    if b not in PATHS:
        raise ScheduleError(f"{arm!r} has no fixed base in the design ({(d['arms'].get(arm) or {}).get('status')})")
    return b


def legal_path(choice: str, root: Path = REPO) -> dict:
    """The base init record and single-execution control of a path: KEPT = SOB1's depth init (the design's pin);
    SPLIT = v1-new's COMPLETE build record (the design's pin, and the one v1-new's committed training plan binds);
    MERGED (superseded) = variant 1's COMPLETE build record (its training plan's init record)."""
    d = DC.recurrence_design()
    if choice == "KEPT":
        k = d["base"]["kept_init"]
        return {"base_init_record": {"path": k["path"], "sha256": k["sha256"]}, "control_arm": DC.SOB1_DEPTH}
    if choice in ("SPLIT", "MERGED"):
        from stages.depth_merge import plan as PL
        arm = "depth_merge_split" if choice == "SPLIT" else "depth_merge"
        p = PL.out_path(arm)
        if not p.is_file():
            raise ScheduleError(f"no committed {arm} training plan: its init record is not bound")
        ir = read_json(p)["init_record"]
        if choice == "SPLIT":
            pin = d["base"]["split_init"]
            if (ir["path"], ir["sha256"]) != (pin["path"], pin["sha256"]):
                raise ScheduleError("v1-new's training plan binds another init record than the design's split_init")
        return {"base_init_record": {"path": ir["path"], "sha256": ir["sha256"]}, "control_arm": arm}
    if choice == "REAL":
        from stages.depth_recurrence import v3_mse as V3
        return {"base_init_record": dict(V3.baseline(root)["init_record"]), "control_arm": "depth_margin_real"}
    if choice in MERGE_BASES:
        from stages.depth_recurrence import ufl_merge as UM
        p = REPO / UM.rel(UM.MERGE_RECORD)
        if not p.is_file():
            raise ScheduleError(f"the {choice} base's merge record is not adopted (the {UM.BUILD_KIND} session)")
        return {"base_init_record": {"path": rel(p, root), "sha256": sha256_file(p)}, "control_arm": UM.UFL_ARM}
    if choice in NEXT_BASES:
        from stages.depth_recurrence import fl_next as FN
        arm = FN.BASES[choice]
        return {"base_init_record": FN.imported_pin(FN.PIN[arm]["selection"], root),
                "control_arm": FN.ARMS[arm]["original_arm"]}
    if choice in FL_BASES:
        from stages.depth_recurrence import v3_mse_fl as FL
        arm = FL.BASES[choice]
        p = FL.selection_record_path(arm)
        if not p.is_file():
            raise ScheduleError(f"the {choice} base's selection init record is not written ({FL.PENDING})")
        return {"base_init_record": {"path": rel(p, root), "sha256": sha256_file(p)}, "control_arm": "depth_loop_real_mse"}
    raise ScheduleError(f"{choice!r} is not one of {PATHS}")


# ---- the recurrent init record ----------------------------------------------------------------------------------

def init_record(arm: str, root: Path = REPO) -> dict:
    """The recurrent init record of ``arm`` over its fixed base (module docstring); REAL's is V3-MSE-R's own
    (`v3_mse_training.init_record`: R's init record holds no shard list)."""
    path = base_of(arm)
    if path == "REAL":
        from stages.depth_recurrence import v3_mse_training as VT
        return VT.init_record(root)
    if path in FL_BASES:
        from stages.depth_recurrence import v3_mse_fl as FL
        return FL.init_record(arm, root)
    if path in MERGE_BASES:
        from stages.depth_recurrence import ufl_merge as UM
        return UM.init_record(root)
    if path in NEXT_BASES:
        from stages.depth_recurrence import fl_next as FN
        return FN.init_record(arm, root)
    base_ref = legal_path(path, root)["base_init_record"]
    bp = root / base_ref["path"]
    if sha256_file(bp) != base_ref["sha256"]:
        raise ScheduleError(f"{base_ref['path']} is not the base the {path} path names")
    base = read_json(bp)
    bck = base["checkpoint"]
    w = bck["shards"][0]["sha256"]
    if bck["files_sha256"]["config.json"] != base_config_of(path)[1]:
        raise ScheduleError("the base's config file is not the one the recurrent config is derived from")
    bad = config_problems(path)
    if bad:
        raise ScheduleError("; ".join(bad))
    cfg_p = recurrent_config_of(path)
    csha = sha256_file(cfg_p)
    sch = schedule(base=path)
    digest = execution_digest(w, csha)
    return {"schema": SCHEMA, "status": "COMPLETE", "arms": [arm], "path": path,
            "root_teacher": base["root_teacher"],
            "commit": {"selected_rows": [{"state_id": f"recurrent_{path.lower()}/{digest[:32]}",
                                          "path": f"the {path} base executed on its 36-logical-layer schedule",
                                          "artifact_digest": digest, "single_shard_sha256": w}]},
            "checkpoint": {"artifact_digest": digest, "artifact_digest_rule": "execution_digest: sha256 over the "
                           "weights' and the config file's sha256 (identify_checkpoint's digest is the base's)",
                           "shards": [{"filename": "model.safetensors", "sha256": w,
                                       "size_bytes": bck["shards"][0]["size_bytes"]}],
                           "files_sha256": {"model.safetensors": w, "config.json": csha},
                           "num_parameters": int(bck.get("num_parameters_counted") or bck["num_parameters"]),
                           "base_artifact_digest": bck["artifact_digest"]},
            "execution": {**{k: sch[k] for k in ("layer_to_block", "root_layer_of_layer", "n_logical_layers",
                                                 "n_parameter_blocks", "spans")},
                          "executions_per_block": [len(s) for s in sch["spans"]],
                          "config": {"path": rel(cfg_p), "sha256": csha}},
            "base": {"init_record": base_ref, "arm": base.get("arm"), "artifact_digest": bck["artifact_digest"]},
            "fixed_by": f"configs/stages/stage-1/depth_recurrence/design.json :: arms.{arm}.base = {path}",
            "relay": {"init": base["relay"]["init"]},
            "staging": "the pod fetches the base's relay copy (its weights and config, re-hashed) and writes the "
                       "recurrent config over the config (depth_merge.train_driver.stage_init)"}


def init_record_path(choice: str) -> Path:
    return INITS / choice / "init_record.json"


def init_record_problems(rec: dict, *, arm: str, root: Path = REPO) -> list[str]:
    """Why ``rec`` is not a legal recurrent initialization of ``arm`` (empty when it is): COMPLETE, for this arm, over
    the base the design fixes for it, the base's weights and verified relay copy, the committed recurrent config, the
    mapping's schedule."""
    bad = []
    if rec.get("schema") != SCHEMA or rec.get("status") != "COMPLETE" or rec.get("arms") != [arm]:
        return [f"not a COMPLETE recurrent init record of {arm}"]
    try:
        if base_of(arm) == "REAL":
            from stages.depth_recurrence import v3_mse_training as VT
            return VT.init_record_problems(rec, root)
        if base_of(arm) in FL_BASES:
            from stages.depth_recurrence import v3_mse_fl as FL
            return FL.init_record_problems(rec, arm, root)
        if base_of(arm) in MERGE_BASES:
            from stages.depth_recurrence import ufl_merge as UM
            return UM.init_record_problems(rec, root)
        if base_of(arm) in NEXT_BASES:
            from stages.depth_recurrence import fl_next as FN
            return FN.init_record_problems(rec, arm, root)
    except ScheduleError as exc:
        return [str(exc)]
    try:
        path = base_of(arm)
        want = legal_path(path, root)["base_init_record"]
    except ScheduleError as exc:
        return [str(exc)]
    if rec.get("path") != path:
        bad.append(f"the record is over the {rec.get('path')} base; the design fixes {path} for {arm}")
    if rec["base"]["init_record"] != want:
        bad.append(f"the base {rec['base']['init_record']} is not the {path} path's {want}")
    bp = root / want["path"]
    if not bp.is_file() or sha256_file(bp) != want["sha256"]:
        return bad + ["the base init record is not here as named"]
    base = read_json(bp)
    if rec["checkpoint"]["files_sha256"]["model.safetensors"] != base["checkpoint"]["shards"][0]["sha256"]:
        bad.append("the weights are not the base's")
    if rec["relay"]["init"] != base["relay"]["init"]:
        bad.append("the relay copy is not the base's")
    if not (base["relay"]["init"] or {}).get("verified"):
        bad.append("the base's relay copy is not verified")
    bad += config_problems(path)
    cfg_p = recurrent_config_of(path)
    if cfg_p.is_file() and rec["checkpoint"]["files_sha256"]["config.json"] != sha256_file(cfg_p):
        bad.append(f"the config is not the committed recurrent config of the {path} base")
    try:
        sch = schedule(base=path)
        if rec["execution"]["layer_to_block"] != sch["layer_to_block"]:
            bad.append("the schedule is not the mapping's")
    except ScheduleError as exc:
        bad.append(str(exc))
    want_digest = execution_digest(rec["checkpoint"]["files_sha256"]["model.safetensors"],
                                   rec["checkpoint"]["files_sha256"]["config.json"])
    if rec["checkpoint"]["artifact_digest"] != want_digest:
        bad.append("the artifact digest is not the execution digest of its weights and config")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedule")
    s.add_argument("--base", choices=("KEPT", "SPLIT"), default="KEPT")
    c = sub.add_parser("config")
    c.add_argument("--base", choices=("KEPT", "SPLIT"), default="KEPT")
    c.add_argument("--write", action="store_true")
    i = sub.add_parser("init-record")
    i.add_argument("--arm", required=True, choices=loop_arms())
    i.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "schedule":
        print(json.dumps(schedule(base=a.base)))
        return 0
    if a.cmd == "config":
        if a.write:
            out = recurrent_config_of(a.base)
            out.write_text(config_text(base=a.base))
            print(rel(out), sha256_file(out))
            return 0
        bad = config_problems(a.base)
        print("the recurrent config is the derivation" if not bad else f"REFUSED: {bad}")
        return 0 if not bad else 1
    doc = init_record(a.arm)
    p = init_record_path(doc["path"])
    if a.write:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"path": rel(p), "artifact_digest": doc["checkpoint"]["artifact_digest"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
