#!/usr/bin/env python3
"""The Stage-1 reasoning-inheritance study's sessions: grant, one-use artifacts, launch, closeout (dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/reasoning_inheritance/launch.py \\
        {issue|launch|closeout|position|grant|stage-resume|archive-evidence} ...

    issue --run-id <run> --expected-usd <x> --hard-cap-usd <y>          the one-use artifact, every funding check
    launch --run-id <run> --scr <dir> --session-commit <sha> --bundle aad_autoinit_<8hex>.bundle --max-price 1.09 \\
        [--data-center-ids A,B] [--resume-from <relay path>@<sha256>]
    closeout --run-id <run> --scr <dir>
    stage-resume --run-id <run> --from <earlier run's scr>                upload its secured evidence to the relay ($0)
    archive-evidence --run-id <run> --from <run's scr>                    the same archive, durable prefix, re-hashed

`shared.study_engineering` is the mechanism (grant, envelope, live position, one use, the shared runner's session,
closeout); this module is the instance: the study's bound files, its one session kind, its pod driver
(`driver.py`), its inputs and how finished work leaves the pod while it runs. Dollar amounts live in the grant
(``logs/stages/stage-1/reasoning_inheritance/budget/approvals/stage1_reasoning_inheritance_grant.json``), never here.

FINISHED WORK LEAVES THE POD AS IT IS WRITTEN. The driver writes every finished file atomically under its evidence
directory (``live/``, at any depth, holds the streams still being written and is never pulled); each poll lists the
directory (an unreadable listing is retried and then leaves "pending" unknown, never 0), tars
the files the dev box does not yet hold at that size, pulls the archive, checks its sha256 and unpacks it under
``<scr>/store/out``. The checkpoints and the mapping go to the private relay from the pod and are re-hashed there
(`driver.relay_upload`). A later attempt resumes from that copy: `stage-resume` packs the store and uploads it at $0;
the launch declares it as a relay input, pulled by the pod at hub speed.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import shlex
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import study_engineering as SE  # noqa: E402

SESSION_KIND = "stage1_reasoning_inheritance"
KIND = "diagnosis"
GPU = "NVIDIA L40S"
LOGS = Path("logs/stages/stage-1/reasoning_inheritance")
DESIGN = "configs/stages/stage-1/reasoning_inheritance/design.json"
SELECTION = "configs/stages/stage-1/reasoning_inheritance/frozen_selection.json"
DRIVER = "scripts/stages/stage-1/reasoning_inheritance/driver.py"
RESUME_DEST = "artifacts/stages/stage-1/reasoning_inheritance/resume"
RELAY_TRANSFER = "transfer/stage1_reasoning_inheritance"

STUDY = SE.Study(
    key="RI-S1", plan_id="stage1.reasoning_inheritance", logs=LOGS,
    grant=Path("logs/stages/stage-1/reasoning_inheritance/budget/approvals/stage1_reasoning_inheritance_grant.json"),
    proposal=LOGS / "plans/proposal.json",
    identity_files=(DESIGN, SELECTION),
    scripts=(DRIVER, "scripts/stages/stage-1/reasoning_inheritance/launch.py",
             "scripts/stages/stage-1/reasoning_inheritance/selection.py",
             "scripts/stages/stage-1/reasoning_inheritance/__init__.py",
             "scripts/stages/stage-2/teacher_modes/packed_full_search.py",
             "scripts/stages/stage-2/teacher_modes/full_search.py",
             "scripts/stages/stage-2/teacher_modes/hybrid_state_eval.py",
             "scripts/stages/stage-2/teacher_modes/packed_inputs.py",
             "scripts/stages/stage-0/calibration_volume/run_battery.py",
             "scripts/stages/stage-0/calibration_volume/dose_driver.py",
             "scripts/shared/evaluation/uncapped_eval.py",
             "scripts/shared/evaluation/decoding.py",
             "scripts/shared/evaluation/eval_set_scoring.py",
             "scripts/shared/eval_sets.py",
             "scripts/shared/forward_baseline.py",
             "scripts/shared/pod/teacher_cache.py"),
    wire_schema="aadistill.stage1.reasoning_inheritance.authorization/v1",
    claims=frozenset({"formal", "evaluation"}), kinds=(KIND,))


class RIAuthorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``stage1_reasoning_inheritance`` branch loads exactly this."""
    STUDY = STUDY


def resume_input(spec: str | None):
    """``<relay path>@<sha256>`` (what `stage-resume` printed) as the pod's relay input, or nothing."""
    if not spec:
        return ()
    from aadistill.infrastructure.session import RelayInput
    from shared.deployment import MAIN_RELAY
    path, _, sha = spec.partition("@")
    if not path.startswith(RELAY_TRANSFER + "/") or len(sha) != 64:
        raise SE.AuthorizationError(f"--resume-from {spec!r} is not <{RELAY_TRANSFER}/...>@<sha256>")
    return (RelayInput(path=path, repo=MAIN_RELAY, dest=RESUME_DEST, sha256=sha),)


def command(launch, ctx, plan, unit_order: str = "pair", driver_extra: str = "") -> str:
    ev, status = SE.evidence_dir(launch, ctx.args.run_id), launch.status()
    work = f"/workspace/{SESSION_KIND}_work"
    resume = ""
    if launch.relay_inputs:
        resume = f"--resume {SE.POD_REPO}/{RESUME_DEST}/{Path(launch.relay_inputs[0].path).name}"
    py = (f"cd {SE.POD_REPO} && HF_HUB_OFFLINE=1 PYTHONPATH={SE.POD_REPO}/src:{SE.POD_REPO}/scripts:"
          f"{SE.POD_REPO}/scripts/stages/stage-1 /opt/train/bin/python")
    cmd = (f"{DRIVER} --run-id {shlex.quote(ctx.args.run_id)} --out {ev} --work {work} --status {status} "
           f"--device cuda --vllm-python /opt/vllm/bin/python --unit-order {unit_order} {driver_extra} {resume}").strip()
    return (f"mkdir -p {ev} {work} && {py} {cmd}; "
            f"grep -qE 'MARKER:(ALL_DONE|RUN_FAILED)' {status} || "
            f"echo \"$(date -u +%Y-%m-%dT%H:%M:%SZ) MARKER:RUN_FAILED\" >> {status}")


# ---- finished work leaves the pod while it runs ---------------------------------------------------------------------

def _pulled_index(st: Path) -> dict:
    p = st / "pulled.json"
    return json.loads(p.read_text()) if p.is_file() else {}


#: every finished file of the evidence directory: never a stream still being written (``live/`` at ANY depth -- the
#: evaluation runners write theirs beside the units they serve) and never a ``.``-prefixed temporary
FIND = "find . -type f ! -path '*/live/*' ! -name '.*'"
LISTED, NO_DIR = "__AAD_LISTING_COMPLETE__", "__AAD_NO_EVIDENCE_DIR__"
LISTING_TRIES, LISTING_TIMEOUT_S = 3, 120


def list_remote(ctx, ev: str, *, hashes: bool = False, tries: int = LISTING_TRIES, sleep=None) -> dict | None:
    """The pod's evidence directory: ``{name: size}`` (or ``{name: sha256}`` with ``hashes``); ``{}`` when the
    directory does not exist yet. A listing that cannot be read -- a timeout, a transport error, a non-zero exit, an
    answer without its completion marker -- is retried ``tries`` times and is then None: never an empty listing, so
    an unreadable pod never reads as "nothing pending"."""
    import time
    sleep = time.sleep if sleep is None else sleep
    body = (f"{FIND} -print0 | xargs -0 -r sha256sum" if hashes else f"{FIND} -printf '%P\\t%s\\n'")
    cmd = (f"if test -d {ev}; then cd {ev} && {body} && echo {LISTED}; else echo {NO_DIR}; fi")
    why = None
    for i in range(tries):
        try:
            res = ctx.target.run(cmd, timeout=LISTING_TIMEOUT_S * (4 if hashes else 1))
            out, rc = getattr(res, "stdout", "") or "", getattr(res, "returncode", None)
        except Exception as exc:  # noqa: BLE001
            out, rc, why = "", None, f"{type(exc).__name__}: {str(exc)[:200]}"
        lines = out.splitlines()
        if rc == 0 and lines and lines[-1].strip() == NO_DIR:
            return {}
        if rc == 0 and lines and lines[-1].strip() == LISTED:
            got = {}
            for line in lines[:-1]:
                if hashes:
                    digest, _, name = line.partition("  ")
                    if len(digest) == 64 and name:
                        got[name.removeprefix("./")] = digest
                else:
                    name, _, size = line.rpartition("\t")
                    if name and size.isdigit():
                        got[name] = int(size)
            return got
        why = why or f"exit {rc}, {len(out)} B, no completion marker"
        if i + 1 < tries:
            sleep(10 * (i + 1))
    ctx.evidence.setdefault("listing_errors", []).append(f"{why} (after {tries} tries)")
    return None


def secure_incremental(launch):
    """on_poll (module docstring). Idempotent; never raises. An unreadable listing leaves ``pending`` unknown (None),
    never 0."""
    def on_poll(ctx) -> None:
        try:
            if ctx.target is None:
                return
            st = SE.store(ctx)
            (st / "out").mkdir(parents=True, exist_ok=True)
            SE._scp(ctx, launch.status(), st / "driver.status", limit_s=120)
            ev = SE.evidence_dir(launch, ctx.args.run_id)
            listing = list_remote(ctx, ev)
            have = _pulled_index(st)
            if listing is None:
                ctx.evidence["secured_files"] = {"files": len(have), "pending": None,
                                                 "listing": "unreadable: nothing is known to be secured"}
                return
            new = sorted(n for n, s in listing.items() if have.get(n) != s)
            if not new:
                ctx.evidence["secured_files"] = {"files": len(have), "pending": 0, "listed": len(listing)}
                return
            n = int(ctx.evidence.get("secure_rounds", 0)) + 1
            lst, tgz = f"/workspace/ri_pull_{n}.list", f"/workspace/ri_pull_{n}.tgz"
            body = "\n".join(new)
            r = ctx.target.run(f"cat > {lst} <<'RIEOF'\n{body}\nRIEOF\ncd {ev} && tar czf {tgz} -T {lst} && "
                               f"sha256sum {tgz} | cut -d' ' -f1", timeout=900)
            digest = ((getattr(r, "stdout", "") or "").strip().splitlines() or [""])[-1]
            dest = st / f"pull_{n}.tgz"
            rc = SE._scp(ctx, tgz, dest, limit_s=1800)
            got = hashlib.sha256(dest.read_bytes()).hexdigest() if dest.is_file() else None
            ok = rc == 0 and got == digest and len(digest) == 64
            if ok:
                with tarfile.open(dest) as t:
                    t.extractall(st / "out", filter="data")
                for name in new:
                    have[name] = listing[name]
                (st / "pulled.json").write_text(json.dumps(have, indent=0, sort_keys=True) + "\n")
                ctx.target.run(f"rm -f {tgz} {lst}", timeout=60)
            if dest.is_file():
                dest.unlink()                #: a failed pull's archive is not kept beside the evidence
            ctx.evidence["secure_rounds"] = n
            #: pending counts the LISTING's files not yet held as listed: a file the pod has since moved (an isolated
            #: part into superseded/) stays in the index until the final listing withdraws it, and must not offset one
            #: still to pull
            ctx.evidence["secured_files"] = {"files": len(have),
                                             "pending": sum(1 for k, v in listing.items() if have.get(k) != v),
                                             "last_round_ok": ok, "last_round_files": len(new)}
            if ok:
                ctx.say(f"secured {len(new)} file(s) ({len(have)} held)")
        except Exception as exc:  # noqa: BLE001
            ctx.evidence.setdefault("secure_errors", []).append(repr(exc)[:300])
    return on_poll


def withdraw_moved(st: Path, listing: dict[str, str]) -> list[dict]:
    """After the pod's FINAL listing is read (``{name: sha256}``): every file this session pulled (``pulled.json``)
    that the listing no longer holds at its path leaves the dev box's active tree, its bytes kept. The pod moves a
    file only into ``superseded/`` (an isolated part, a generations file composed again): where the listing holds
    the same bytes there, the dev box's copy goes to that path (or, already pulled there, the active duplicate is
    removed); otherwise it goes under ``superseded/_withdrawn_on_pod/``. So a part the pod isolated never counts in
    the dev box's completion check or rides a resume archive into the next attempt. Returns what moved."""
    out, have, moved = st / "out", _pulled_index(st), []
    there: dict[str, list[str]] = {}
    for name, digest in listing.items():
        if "superseded" in Path(name).parts:
            there.setdefault(digest, []).append(name)
    for name in sorted(n for n in have if n not in listing):
        src = out / name
        rec = {"path": name}
        if src.is_file():
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            cand = sorted((m for m in there.get(digest, []) if Path(m).name == Path(name).name),
                          key=lambda m: -len(os.path.commonprefix([m, name])))
            dest_rel = cand[0] if cand else str(Path("superseded") / "_withdrawn_on_pod" / name)
            dest = out / dest_rel
            if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
                src.unlink()
                rec.update(action="removed: the pod's superseded copy is on the dev box", kept_at=dest_rel)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dest)
                rec.update(action="moved", kept_at=dest_rel)
            rec["sha256"] = digest
        else:
            rec["action"] = "not on the dev box"
        have.pop(name, None)
        moved.append(rec)
    if moved:
        (st / "pulled.json").write_text(json.dumps(have, indent=0, sort_keys=True) + "\n")
    return moved


def final_hash_check(launch, ctx) -> dict:
    """At closeout: the pod's FINAL listing with every file's sha256 against the dev box's copy (``<scr>/store/out``),
    once every pulled file the pod has since moved is withdrawn from the dev box's active tree (`withdraw_moved`).
    A file the dev box lacks or holds with other bytes is pulled again (its index entry dropped) and checked once more;
    the result is ``verified`` only when every listed file matches."""
    st = SE.store(ctx)
    ev = SE.evidence_dir(launch, ctx.args.run_id)
    out: dict = {"utc": None}
    for attempt in range(2):
        listing = list_remote(ctx, ev, hashes=True)
        if listing is None:
            out.update(verified=False, why="the final listing could not be read")
            break
        withdrawn = withdraw_moved(st, listing)
        out["withdrawn"] = out.get("withdrawn", []) + withdrawn
        local = {n: (hashlib.sha256((st / "out" / n).read_bytes()).hexdigest() if (st / "out" / n).is_file() else None)
                 for n in listing}
        bad = sorted(n for n, h in listing.items() if local[n] != h)
        out.update(files=len(listing), mismatched=[n for n in bad if local[n] is not None][:20],
                   missing_here=[n for n in bad if local[n] is None][:20], n_bad=len(bad), verified=not bad)
        if not bad or attempt == 1:
            break
        have = _pulled_index(st)
        for n in bad:
            have.pop(n, None)
        (st / "pulled.json").write_text(json.dumps(have, indent=0, sort_keys=True) + "\n")
        secure_incremental(launch)(ctx)
    import datetime as _dt
    out["utc"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ctx.evidence["final_listing"] = out
    return out


def report_secured(out: Path) -> bool:
    """The session's report is on the dev box: ``report.json``, or -- a PAIR session (`depth_merge.pair_driver`: one
    evidence directory per arm under ``out``) -- ``pair.json`` and every arm it names with its own ``<arm>/report.json``.
    A pair writes no session-level ``report.json``: the gate that required one could never pass for it and held a pod
    whose every product was secured (v3_mse_fl_train_20261215_153450, 2026-12-16)."""
    out = Path(out)
    if (out / "report.json").is_file():
        return True
    p = out / "pair.json"
    if not p.is_file():
        return False
    try:
        arms = json.loads(p.read_text()).get("arms") or {}
    except ValueError:
        return False
    return bool(arms) and all((out / a / "report.json").is_file() for a in arms)


def products_secured(launch):
    def check(ctx, *_a, **_k) -> tuple[bool, str]:
        import time
        for i in range(3):                     #: a transient transfer failure is retried, never a reason to hold the pod
            secure_incremental(launch)(ctx)
            if (ctx.evidence.get("secured_files") or {}).get("pending") == 0:
                break
            time.sleep(10 * (i + 1))
        st = SE.store(ctx)
        status = (st / "driver.status").read_text() if (st / "driver.status").is_file() else ""
        sec = ctx.evidence.get("secured_files") or {}
        done = "MARKER:ALL_DONE" in status
        fin = final_hash_check(launch, ctx) if sec.get("pending") == 0 else {"verified": False}
        ok = done and sec.get("pending") == 0 and fin.get("verified") and report_secured(st / "out")
        final = ("verified" if fin.get("verified") else fin.get("why") or f"{fin.get('n_bad')} files differ")
        why = (f"every finished file is on the dev box ({sec.get('files')} files, each sha256 equal to the pod's "
               f"final listing)" if ok else
               f"not all finished work is secured (driver done: {done}, pending: {sec.get('pending')}, final "
               f"listing: {final})")
        return ok, why
    return check


def resume_archive(src_scr: Path, tgz: Path, extra: tuple[str, ...] = ()) -> Path:
    """The earlier run's secured ``mapping``, ``records`` and ``eval``, plus the ``extra`` files (paths relative to
    the store's ``out``), as one gzip tar."""
    out = Path(src_scr) / "store" / "out"
    if not (out / "records").is_dir():
        raise SE.AuthorizationError(f"{out} holds no secured records to resume from")
    with tarfile.open(tgz, "w:gz") as t:
        for sub in ("mapping", "records", "eval"):
            if (out / sub).is_dir():
                t.add(out / sub, arcname=sub)
        for rel in extra:
            if not (out / rel).is_file():
                raise SE.AuthorizationError(f"{out / rel}: no such file to carry")
            t.add(out / rel, arcname=rel)
    return tgz


def stage_resume(run_id: str, src_scr: Path, *, prefix: str = RELAY_TRANSFER, name: str = "resume.tgz",
                 verify: bool = False, extra: tuple[str, ...] = ()) -> str:
    """The earlier run's secured evidence as one archive on the relay ($0, the dev box's uplink). Prints the
    ``--resume-from`` value. ``archive-evidence`` calls it with the study's durable prefix and ``verify``: the
    archive is downloaded again into a fresh cache and re-hashed before its location is printed. ``extra``: further
    files of the store a caller's next attempt needs (`resume_archive`)."""
    from huggingface_hub import HfApi, hf_hub_download
    from shared.deployment import MAIN_RELAY
    with tempfile.TemporaryDirectory() as tmp:
        tgz = resume_archive(Path(src_scr), Path(tmp) / "resume.tgz", extra)
        h = hashlib.sha256()
        with open(tgz, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        sha = h.hexdigest()
        path = f"{prefix}/{run_id}/{sha[:16]}/{name}"
        HfApi().upload_file(path_or_fileobj=str(tgz), path_in_repo=path, repo_id=MAIN_RELAY, repo_type="model",
                            commit_message=f"stage1 reasoning inheritance: {name} for {run_id}")
        if verify:
            got = Path(hf_hub_download(MAIN_RELAY, path, repo_type="model", cache_dir=str(Path(tmp) / "fresh")))
            if hashlib.sha256(got.read_bytes()).hexdigest() != sha:
                raise SE.AuthorizationError(f"{path}: the relay copy does not hash to {sha}")
    return f"{path}@{sha}"


# ---- the launch ------------------------------------------------------------------------------------------------------

def the_authorization_is_in_the_session_commit(ctx) -> tuple[bool, str]:
    """The pod checks out the session commit, so the artifact its setup loads must be IN that commit, byte for byte.
    ri_diagnosis_20261113_103414 passed every other gate, then died in setup (AUTHORIZATION_MISMATCH, $0.1153): the
    artifact was committed after the commit the bundle carried. Order: commit code, issue, commit the artifact (that
    commit is the session commit), stage its bundle, launch."""
    import subprocess
    rel = str(STUDY.authorization_path(ctx.args.run_id))
    blob = subprocess.run(["git", "show", f"{ctx.args.session_commit}:{rel}"], cwd=REPO, capture_output=True)
    here = (REPO / rel).read_bytes() if (REPO / rel).is_file() else None
    if blob.returncode != 0 or blob.stdout != here:
        return False, f"{rel} is not in session commit {ctx.args.session_commit[:12]} as issued; commit it first"
    return True, f"the authorization is in session commit {ctx.args.session_commit[:12]}"


def launch_spec(minutes: float = 0.0, resume_from: str | None = None, unit_order: str = "pair",
                driver_extra: str = "") -> SE.Launch:
    from aadistill.infrastructure.session import LocalAsset
    d = json.loads((REPO / DESIGN).read_text())

    def asset(path: str) -> LocalAsset:
        return LocalAsset(repo_path=path, dest_name=Path(path).name, install_to=str(Path(path).parent))
    #: the calibration items and the state-evaluation suite the search read, and the verified TriviaQA copy (with
    #: the battery it sits in), all dev-box-only and small (~24 MB)
    assets = (asset("artifacts/stages/stage-2/teacher_modes/calibration_v3"),
              asset("artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3"),
              asset("artifacts/stages/stage-3/eval/battery_v2"))
    launch = SE.Launch(
        session_kind=SESSION_KIND, authorization=RIAuthorization, teacher_model=d["teacher"]["model"],
        teacher_revision=d["teacher"]["revision"], kind=KIND, local_assets=assets, disk_gb=150,
        relay_inputs=resume_input(resume_from), driver=DRIVER,
        extra_prechecks=(the_authorization_is_in_the_session_commit,), validation_minutes=float(minutes), setup_minutes=25.0,
        contingency_fraction=0.10, description="RI-S1: the frozen mapping, D/W/DW, state evaluation and eval-set-1",
        artifact_spec="configs/stages/stage-1/reasoning_inheritance/artifacts.json",
        teardown_note=("delete the pod, verify from the provider that it is gone, STOP; every finished file is on the "
                       "dev box and the checkpoints and the mapping on the relay; nothing stays on the provider"))
    import dataclasses
    return dataclasses.replace(launch, command=functools.partial(command, launch, unit_order=unit_order,
                                                                 driver_extra=driver_extra),
                               on_poll=secure_incremental(launch), products_secured=products_secured(launch))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("stage-resume", "archive-evidence"):
        import argparse
        ap = argparse.ArgumentParser(prog=f"RI-S1 {argv[0]}")
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--from", dest="src", required=True)
        a = ap.parse_args(argv[1:])
        if argv[0] == "stage-resume":
            print(stage_resume(a.run_id, Path(a.src)))
        else:
            d = json.loads((REPO / "configs/stages/stage-1/reasoning_inheritance/design.json").read_text())
            print(stage_resume(a.run_id, Path(a.src), prefix=f"{d['products']['relay_prefix']}/evidence",
                               name="evidence.tgz", verify=True))
        return 0
    minutes, resume = 0.0, None
    if "--minutes" in argv:
        i = argv.index("--minutes")
        minutes = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if "--resume-from" in argv:
        i = argv.index("--resume-from")
        resume = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    driver_extra = ""
    if "--driver-extra" in argv:               #: driver execution flags (group order, kinds, knobs, time box)
        i = argv.index("--driver-extra")
        driver_extra = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
        if any(c in driver_extra for c in ";&|`$<>"):
            raise SystemExit(f"--driver-extra {driver_extra!r}: driver flags only")
    unit_order = "pair"
    if "--unit-order" in argv:                 #: driver.UNIT_ORDERS; recorded in the artifact's conditions
        i = argv.index("--unit-order")
        unit_order = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if argv and argv[0] == "issue":
        import argparse
        ap = argparse.ArgumentParser(prog="RI-S1 issue")
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--expected-usd", type=float, required=True)
        ap.add_argument("--hard-cap-usd", type=float, required=True)
        ap.add_argument("--dry-run", action="store_true")
        ap.add_argument("--out", default=None)
        ap.add_argument("--note", default="")
        x = ap.parse_args(argv[1:])
        conditions = {"design_sha256": SE.sha256_file(REPO / DESIGN), "selection_sha256": SE.sha256_file(REPO / SELECTION),
                      "resume_from": resume or "", "unit_order": unit_order, "driver_extra": driver_extra}
        try:
            path = SE.issue(STUDY, x.run_id, expected_usd=x.expected_usd, hard_cap_usd=x.hard_cap_usd,
                            dry_run=x.dry_run, out=Path(x.out) if x.out else None, note=x.note, kind=KIND,
                            conditions=conditions)
        except SE.AuthorizationError as exc:
            print(f"REFUSED at $0: {exc}")
            return 11
        print(path)
        return 0
    return SE.cli(STUDY, lambda: launch_spec(minutes, resume, unit_order, driver_extra), argv, gpu=GPU,
                  description=__doc__.split("\n")[0])


if __name__ == "__main__":
    raise SystemExit(main())
