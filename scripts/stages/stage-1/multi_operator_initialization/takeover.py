"""An earlier attempt's secured evidence taken over by a later attempt of the same kind -- one implementation for this
experiment's single-arm drivers (maintainer brief 2026-12-29: the recalibration reuses moi_prep's corrected archive
takeover and source-chain check instead of a simplified copy).

The source is the launcher's resume archive (a gzip tar with its manifest: `depth_merge.session.stage_resume`, what a
pod receives through ``--resume``), that archive's directory, or the session directory holding it (``<scr>/store/out``).
Refused -- never read as nothing to resume -- for: a missing source; an unreadable, truncated or non-tar archive; a
manifest of another schema, kind or arm, or naming a plan, or no source run, or no files; a taken file the manifest
does not name or names at other bytes, or a named file that did not arrive; an earlier report or takeover record of
another driver (its schema), of another run than the manifest's source run, or two that disagree on the run or the
chain; and a source holding none of the driver's reusable evidence. Every check runs BEFORE the earlier attempt's own
files are left behind and before any of its runs is admitted; a refused source leaves none of its files. The chain is
the source run, then the runs the source's own takeover record (else its report) inherited -- so A -> B -> C stands
whether or not B lived to write its report. The earlier attempt's report and takeover record never arrive as this
attempt's (its completion is never inherited); the reusable evidence stays at its relative paths, and each driver
decides which of it is reusable under its own identity.

`prep_driver` keeps its own copy of this logic byte for byte: it is one of the sealed lambda = 0.019 calibration's
implementation files (`prep_driver.IMPLEMENTATION_FILES`), whose full-MOS readings the robust recalibration reuses, so
its bytes are that identity's. The tests hold this module to it on every case it decides (`tests/test_recal_chain.py`);
its spec (`prep_spec`) leaves the two checks prep never had -- the manifest's and the report's schema -- unchecked.
"""
from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path

from stages.multi_operator_initialization import common as C

MANIFEST = "resume_manifest.json"
MANIFEST_SCHEMA = "aadistill.dmr1.resume_manifest/v1"       #: `depth_merge.session.resume_manifest`


class Refused(RuntimeError):
    pass


@dataclass(frozen=True)
class Spec:
    """What one driver's takeover is: its kind and arm, its takeover record's schema, its report's schema (None: not
    checked), the manifest schema it accepts (None: not checked), its reusable evidence (relative files, or
    directories ending in ``/``), and the earlier attempt's own files and directories it leaves behind."""
    kind: str
    arm: str
    restored_schema: str
    report_schema: str | None
    evidence: tuple[str, ...]
    attempt_files: tuple[str, ...] = ("report.json", "restored.json")
    attempt_dirs: tuple[str, ...] = ()
    manifest_schema: str | None = MANIFEST_SCHEMA


def resume_root(resume: Path) -> Path:
    """The earlier attempt's ``out``: the archive (rooted at the earlier ``store/out``), that directory, or the session
    directory holding it."""
    resume = Path(resume)
    if resume.is_dir() and not (resume / "report.json").is_file() and (resume / "store" / "out").is_dir():
        return resume / "store" / "out"
    return resume


def manifest_problems(manifest: dict, spec: Spec) -> list[str]:
    """The archive's manifest is this kind's: its schema, its kind, no other arm and no plan, a source run, files."""
    bad = []
    if spec.manifest_schema is not None and manifest.get("schema") != spec.manifest_schema:
        bad.append(f"the archive's manifest is {manifest.get('schema')!r}, not {spec.manifest_schema}")
    if manifest.get("kind") != spec.kind:
        bad.append(f"the archive is {manifest.get('kind')!r}'s evidence, not {spec.kind}'s")
    if manifest.get("arm") not in (None, spec.arm) or manifest.get("plan"):
        bad.append(f"the archive binds arm {manifest.get('arm')!r} or a training plan; {spec.kind}'s binds neither")
    if not isinstance(manifest.get("source_run"), str) or not manifest.get("source_run"):
        bad.append("the archive's manifest names no source run")
    if not isinstance(manifest.get("files_sha256"), dict):
        bad.append("the archive's manifest names no files")
    return bad


def _runs(x) -> bool:
    return isinstance(x, list) and all(isinstance(r, str) and r for r in x)


def source_chain(out: Path, taken: list[str], manifest: dict | None, spec: Spec) -> tuple[list[str], list[str]]:
    """The runs the taken-over records may come from, and why the source does not stand (empty when it does)
    (module docstring): with a manifest every taken file is one it names at the bytes it names and every file it names
    arrived; the earlier takeover record and report are this driver's, their run the manifest's source run, and --
    beside each other -- the same run and chain."""
    out = Path(out)
    bad: list[str] = []
    names = (manifest or {}).get("files_sha256") or {}
    src = (manifest or {}).get("source_run")
    if manifest is not None:
        here = [r for r in taken if r != MANIFEST]
        extra = sorted(r for r in here if r not in names)
        if extra:
            bad.append(f"taken over but not named by the archive's manifest: {extra[:5]}")
        differ = sorted(r for r in here if r in names and C.sha256_file(out / r) != names[r])
        if differ:
            bad.append(f"not the bytes the archive's manifest names: {differ[:5]}")
        missing = sorted(k for k in names if not (out / k).is_file())
        if missing:
            bad.append(f"named by the manifest, not taken over: {missing[:5]}")

    def read(rel: str):
        if rel not in taken:
            return None
        try:
            return C.read_json(out / rel)
        except ValueError as exc:
            bad.append(f"the earlier attempt's {rel} is unreadable ({exc})")
            return None
    res, rep = read("restored.json"), read("report.json")
    if res is not None:
        if res.get("schema") != spec.restored_schema:
            bad.append("restored.json is not a takeover record of this driver")
        if res.get("problems"):
            bad.append("the earlier attempt's own takeover was refused")
        if not isinstance(res.get("run_id"), str) or not res.get("run_id") or not _runs(res.get("source_runs")):
            bad.append("restored.json names no run or no list of runs")
        elif src is not None and res["run_id"] != src:
            bad.append(f"restored.json is run {res['run_id']!r}'s, the archive's source run is {src!r}")
    if rep is not None:
        chain_ok = _runs(rep.get("attempt_chain") or [])
        if spec.report_schema is not None and rep.get("schema") != spec.report_schema:
            bad.append(f"report.json is {rep.get('schema')!r}'s report, not this driver's ({spec.report_schema})")
        if not isinstance(rep.get("run_id"), str) or not rep.get("run_id") or not chain_ok:
            bad.append("report.json names no run or no list of runs")
        elif src is not None and rep["run_id"] != src:
            bad.append(f"report.json is run {rep['run_id']!r}'s, the archive's source run is {src!r}")
        elif res is not None and isinstance(res.get("run_id"), str) and (
                rep["run_id"] != res["run_id"] or list(rep.get("attempt_chain") or []) != res.get("source_runs")):
            bad.append("report.json and restored.json do not name the same run and chain")
    owner = src or (res or {}).get("run_id") or (rep or {}).get("run_id")
    inherited = (res.get("source_runs") if res is not None and _runs(res.get("source_runs")) else
                 list(rep.get("attempt_chain") or []) if rep is not None and _runs(rep.get("attempt_chain") or [])
                 else [])
    chain = [x for x in [owner, *inherited] if isinstance(x, str) and x]
    return list(dict.fromkeys(chain)), bad


def _reusable(rel: str, spec: Spec) -> bool:
    return rel in spec.evidence or any(rel.startswith(d) for d in spec.evidence if d.endswith("/"))


def take_over(resume: Path, out: Path, run_id: str | None, spec: Spec, *, error=Refused) -> dict:
    """The earlier attempt's secured evidence into this attempt's ``out`` at the same relative paths (module
    docstring; `teacher_parent_initialization.train_driver.take_over` copies, never over a file, never a live stream).
    The takeover record (``restored.json``, with this attempt's ``run_id``) is written before anything is measured;
    a refusal raises ``error`` after it."""
    from stages.teacher_parent_initialization import train_driver as TD
    resume, out = Path(resume), Path(out)
    if not resume.exists():
        raise error(f"--resume {resume}: no such archive or directory")
    if resume.is_file():
        try:
            ok = tarfile.is_tarfile(resume)
            if ok:
                with tarfile.open(resume) as t:
                    t.getmembers()
        except (tarfile.TarError, OSError, EOFError) as exc:
            raise error(f"--resume {resume}: an unreadable archive ({exc})") from exc
        if not ok:
            raise error(f"--resume {resume}: not an archive")

    def files() -> set[str]:
        return {q.relative_to(out).as_posix() for q in out.rglob("*") if q.is_file()}
    before = files()
    got = TD.take_over(resume_root(resume), out)
    taken = sorted(files() - before)
    manifest, bad = None, []
    if MANIFEST in taken:
        try:
            manifest = C.read_json(out / MANIFEST)
        except ValueError as exc:
            bad.append(f"the archive's manifest is unreadable ({exc})")
            manifest = {}
        bad += manifest_problems(manifest, spec)
    chain, chain_bad = source_chain(out, taken, manifest, spec)
    bad += chain_bad
    left = [r for r in taken if r in spec.attempt_files or r.startswith(spec.attempt_dirs)]
    kept = [r for r in taken if r not in left]
    reusable = [r for r in kept if _reusable(r, spec)]
    if not bad and not reusable:
        bad.append(f"{resume} holds none of this driver's evidence ({list(spec.evidence)}): refused, never read as a "
                   "fresh run")
    for r in (taken if bad else left):              #: a refused source leaves nothing; a verified one its evidence
        (out / r).unlink()
    doc = {"schema": spec.restored_schema, "run_id": run_id, "from": str(resume),
           "archive_sha256": C.sha256_file(resume) if resume.is_file() else None, "root": got.get("from"),
           "source_run": (manifest or {}).get("source_run") or (chain[0] if chain else None),
           "source_runs": [] if bad else chain, "taken": [] if bad else kept, "reusable": [] if bad else reusable,
           "left_behind": taken if bad else left, "manifest_present": manifest is not None, "problems": bad,
           "utc": C.utc()}
    C.write_json(out / "restored.json", doc)
    if bad:
        raise error(f"the resume source is not this driver's evidence: {bad}")
    return doc


def prep_spec(root: Path = C.REPO) -> Spec:
    """moi_prep's takeover as `prep_driver.take_over` decides it (its constants; no manifest or report schema check):
    the parity reference this module is held to."""
    from stages.multi_operator_initialization import prep_driver as PD
    arm = C.hybrid_arm(root)
    return Spec(kind=C.kinds(root)["prep"], arm=arm, restored_schema=PD.RESTORED_SCHEMA, report_schema=None,
                evidence=PD.evidence_files(arm), attempt_files=PD.ATTEMPT_FILES, attempt_dirs=PD.ATTEMPT_DIRS,
                manifest_schema=None)
