"""A research study's sessions: grant, cumulative envelope, one-use authorization, live position, session and closeout.

One mechanism for every study's engineering validation (Research A's A-E,
Research B's B-E) and for a study's formal PHASE (Research A's D4-scale study:
one grant, several session kinds -- a `Study` with formal ``claims`` and its
``kinds``; a kind may claim less, ``kind_claims``, as the phase's engineering
check claims engineering_validation only). The instance -- which grant, which files bind the study,
which scripts run, where its runs live, which driver and inputs the pod gets --
is a `Study` and a `Launch` its own module declares. Dollar amounts live in the
grant document, never here (P3).

* GRANT. Written only from the maintainer's decision, at ``Study.grant`` under
  the study's experiment ``budget/approvals/`` (`shared.budget_records`), ``status: "granted"``. Until then the study holds
  a PROPOSAL (``Study.proposal``, ``status: "proposed"``) beside its plans. The
  issuer refuses a proposal, except for a dry run: that artifact is written
  outside the run directory, carries ``stage_conditions.dry_run = "true"``, and
  every launch check that could lead to a provider resource refuses it. A
  grant funds its own study only -- never another grant's remainder, never the
  account balance.
* ENVELOPE. The grant's ceiling less every session of this study: its
  closeout's all-in cost; a session that created a provider resource and
  records no closeout cost is an unknown, and refuses.
* LIVE POSITION. `shared.project_position.position` on the provider read NOW,
  which fails closed: an unknown or errored provider part, a pod in the
  account, a volume no live record owns, an unposted session or a campaign
  subrun whose teardown is unconfirmed. The hard cap must fit what the
  project cap leaves and what the envelope leaves; the account balance must
  cover it, as a necessary condition and never as headroom.
* ONE USE. One artifact per run id, never re-issued; a launch refuses an
  artifact whose run has already created a resource or closed out.
* CLOSURE. A study the maintainer has closed carries a ``closed`` block in
  its grant (the decision, its UTC time and its source; the grant's own
  content and amounts stay as they were). `require_open` is the one study-level
  gate: `grant` (so `issue` and the funding precheck), `launch_main` before it
  reads an artifact or the provider, and the runner's first precheck all
  refuse a closed study, whatever its kind and however old its artifact.
  Read-only work (reports, rescoring, archives, identity reviews) reads the
  grant through `grant_record`, which funds nothing and never refuses it.
* PHASES. A kind may be funded by a grant of its own (``Study.kind_grants``:
  the kind, its grant, its proposal): `grant(kind=...)` reads that grant (its
  proposal on a dry run), and its envelope counts only that kind's runs, so a
  later phase never inherits an earlier phase's remainder and an earlier phase
  never spends a later one's. The study grant's ``kinds.<kind>.closed`` closes
  ONE kind (`require_kind_open`): nothing of it is issued or launched, while
  the study, its other kinds, closeout, retention and reports stay open.

`session_spec` builds the session on the shared runner
(`aadistill.infrastructure.session_runner`), the same chain H1-PA's sessions
ran: the provider reconciliation, the prechecks below, the watchdog and the
hard deadline derived from the accepted price, setup (the pinned train and
vLLM environments, the teacher at its revision), the driver, the evidence
relay on every poll, collection, teardown and the provider's confirmation.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from functools import partial
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aadistill.governance.authorization import (ActionPolicy, AuthorizationError,
                                                SpendAuthorization, harness_source_digest)
from aadistill.infrastructure.manifest import sha256_file, sha256_json

REPO_ROOT = Path(__file__).resolve().parents[2]
POD_REPO = "/workspace/aad"
#: container disk rate (the provider's pricing record; `h1_generation_launch.DISK_USD_PER_GB_MONTH`)
DISK_USD_PER_GB_MONTH = 0.10
#: the watchdog's time to act on the hard deadline
TERMINATION_MINUTES = 1.25
EVIDENCE_ARCHIVE = "evidence.tgz"
REPORT = "report.json"
CLAIMS = {"authorizes_engineering_validation": "engineering_validation", "authorizes_formal": "formal",
          "authorizes_training": "training", "authorizes_evaluation": "evaluation",
          "authorizes_teacher_generation": "teacher_generation", "authorizes_paid_storage": "paid_storage"}


@dataclass(frozen=True)
class Study:
    """What binds one study's sessions: an engineering validation, or a formal phase's kinds."""
    key: str                                  #: "A-E", "B-E", "A-D4"
    plan_id: str
    logs: Path                                #: the experiment's log area (runs live under it)
    grant: Path                               #: <experiment logs>/budget/approvals/<...>.json, the maintainer's
    proposal: Path                            #: the proposal beside the study's plans
    identity_files: tuple[str, ...]           #: the bound files: design, preregistration, check config...
    scripts: tuple[str, ...]                  #: every script the session runs, beyond src/aadistill
    wire_schema: str
    #: what every artifact of this study claims, exactly (`CLAIMS`'s actions); an engineering validation by default
    claims: frozenset = frozenset({"engineering_validation"})
    #: the session kinds an artifact may name (its ``stage_conditions.kind``)
    kinds: tuple[str, ...] = ("engineering_validation",)
    #: (kind, claims) for a kind that claims other than ``claims``: a formal phase's engineering check
    #: claims engineering_validation only, under the phase's one grant
    kind_claims: tuple[tuple[str, frozenset], ...] = ()
    #: (kind, grant, proposal) for a kind funded by a grant of its own (module docstring: PHASES)
    kind_grants: tuple[tuple[str, Path, Path], ...] = ()

    def grant_of(self, kind: str | None = None) -> tuple[Path, Path]:
        """(grant, proposal) that fund ``kind``: its own when it has one, else the study's."""
        for k, g, p in self.kind_grants:
            if k == kind:
                return Path(g), Path(p)
        return self.grant, self.proposal

    @property
    def formal(self) -> bool:
        return "formal" in self.claims

    def claims_of(self, kind: str | None = None) -> frozenset:
        """Exactly what an artifact of `kind` claims (the study's claims unless the kind declares its own)."""
        return frozenset(dict(self.kind_claims).get(kind or self.kinds[0], self.claims))

    def policy(self, kind: str | None = None) -> ActionPolicy:
        return ActionPolicy(
            policy_id=self.plan_id, allowed=self.claims_of(kind), wire_claims=CLAIMS,
            wire_schema=self.wire_schema, plan_hash_key="study_identity_sha256",
            enforcement=("the launcher refuses a pod unless this artifact is bound to the study identity and the "
                         "harness on disk, is not a dry run, has not been used, and its hard cap covers the planned "
                         "all-in bound and fits the project cap as the provider bills it at launch; setup re-checks "
                         "the binding on the pod; one artifact funds one run inside the grant's envelope"))

    def run_dir(self, run_id: str) -> Path:
        if "/" in run_id or run_id in ("", ".", ".."):
            raise AuthorizationError(f"run id {run_id!r} must be one path segment")
        return self.logs / "runs" / run_id

    def authorization_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "governance/authorization.json"


def claimed(auth) -> frozenset:
    """The `CLAIMS` actions an artifact grants."""
    return frozenset(a for a in CLAIMS.values() if auth.allows(a))


class EngineeringAuthorization(SpendAuthorization):
    """A study's session artifact type (engineering or a formal phase). Each study declares its own subclass naming
    ``STUDY``, so setup's branch for that study's session kind loads exactly that type
    (`tests/integration/test_session_kind_dispatch.py`)."""
    STUDY = None

    @classmethod
    def load(cls, path, *, policy=None, allow_dry_run: bool = False):
        if cls.STUDY is None:
            raise AuthorizationError(f"{cls.__name__} names no study; declare a subclass with STUDY")
        return load_authorization(cls.STUDY, path, allow_dry_run=allow_dry_run, cls=cls)


def require_on_pod(auth: SpendAuthorization, study: Study, session_plan_hash: str, root: str = ".",
                   kind: str | None = None) -> dict:
    """Setup's (and a formal driver's) check on the pod, from the pod's own files: the plan and study
    identity, the harness, exactly the study's claims, the session's kind, never a dry run."""
    ident = identity_hash(study, root)
    auth.require_plan(session_plan_hash)
    auth.require_plan(ident)
    h = auth.require_harness(root)
    want = kind or study.kinds[0]
    if claimed(auth) != study.claims_of(want):
        raise AuthorizationError(f"the artifact claims {sorted(claimed(auth))}, not {study.key}'s "
                                 f"{sorted(study.claims_of(want))} for a {want!r} session")
    sc = auth.stage_conditions or {}
    if sc.get("dry_run") != "false":
        raise AuthorizationError("a dry-run artifact funds nothing")
    if sc.get("kind") != want:
        raise AuthorizationError(f"the artifact funds a {sc.get('kind')!r} session, not {want!r}")
    return {"identity": ident, "harness": h["digest"], "kind": want, "authorization_id": auth.authorization_id}


def load_authorization(study: Study, path, *, allow_dry_run: bool = False, cls=SpendAuthorization):
    """The artifact under the study's policy: an engineering validation and nothing else; a dry-run
    artifact only where the caller says it is reading one."""
    path = Path(path)
    if not path.is_file():
        raise AuthorizationError(f"no authorization at {path}: nothing was issued for this run")
    #: the kind it names picks the policy; the base loader's checks (its own sha256, no claim beyond that
    #: policy) then run before anything else is read, building an instance of `cls`
    kind = ((json.loads(path.read_text()).get("stage_conditions") or {}).get("kind"))
    if kind not in study.kinds:
        raise AuthorizationError(f"{path} names kind {kind!r}, not a kind of {study.key} ({list(study.kinds)})")
    auth = SpendAuthorization.load.__func__(cls, path, policy=study.policy(kind))
    if auth.plan_id != study.plan_id:
        raise AuthorizationError(f"{path} is for {auth.plan_id}, not {study.plan_id}")
    if claimed(auth) != study.claims_of(kind):
        raise AuthorizationError(f"{path} is not an authorization of {study.key} (a {kind!r} artifact claims "
                                 f"{sorted(study.claims_of(kind))}, this one {sorted(claimed(auth))})")
    if (auth.stage_conditions or {}).get("dry_run") == "true" and not allow_dry_run:
        raise AuthorizationError(f"{path} is a DRY-RUN artifact; it funds nothing and creates nothing")
    return auth


def identity(study: Study, root: Path = REPO_ROOT) -> dict:
    root = Path(root)
    return {"study": study.key, "files": [{"path": f, "sha256": sha256_file(root / f)} for f in study.identity_files]}


def identity_hash(study: Study, root: Path = REPO_ROOT) -> str:
    return sha256_json(identity(study, root))


def harness_files(study: Study, root: Path = REPO_ROOT) -> tuple[str, ...]:
    root = Path(root)
    core = sorted(p.relative_to(root).as_posix() for p in (root / "src/aadistill").rglob("*.py")
                  if "__pycache__" not in p.parts)
    return tuple(core) + tuple(s for s in study.scripts if s not in core)


def git_head(root: Path = REPO_ROOT) -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return r.stdout.strip() or None


# ---- grant and envelope ------------------------------------------------------------------------------------

GRANT_FIELDS = ("study", "ceiling_usd", "per_session_hard_cap_usd", "project_cumulative_cap_usd", "gpu",
                "max_price_usd_per_hour", "granted_by", "decision")
#: a formal phase's hardware boundary: the cards it may use, each with its highest price per GPU, and the
#: most GPUs one pod may hold (one pod at a time, P12.1)
PHASE_GRANT_FIELDS = ("study", "ceiling_usd", "per_session_hard_cap_usd", "project_cumulative_cap_usd", "gpus",
                      "gpu_count_max", "granted_by", "decision")


def grant_record(study: Study, root: Path = REPO_ROOT) -> dict:
    """The grant as recorded, open or closed: what read-only work reads (an envelope, a reconciliation, an identity
    review). It funds nothing; `grant` is the funding read."""
    p = Path(root) / study.grant
    if not p.is_file():
        raise AuthorizationError(f"no grant at {study.grant}")
    return {**json.loads(p.read_text()), "_source": str(study.grant)}


def closure(study: Study, root: Path = REPO_ROOT) -> dict | str | None:
    """The maintainer's closure of the study (its grant's ``closed`` block), or None while the study is open."""
    p = Path(root) / study.grant
    return (json.loads(p.read_text()).get("closed") or None) if p.is_file() else None


def require_open(study: Study, root: Path = REPO_ROOT) -> None:
    """Refuse every new execution of a closed study: no kind is issued and no artifact, however old, is launched."""
    c = closure(study, root)
    if c:
        why = c if isinstance(c, str) else f"{c.get('utc')}, {c.get('decision')}"
        raise AuthorizationError(f"{study.key} is CLOSED ({study.grant} :: closed: {why}); nothing is issued or "
                                 "launched under it, and a new execution needs a new study and grant")


def kind_closure(study: Study, kind: str | None, root: Path = REPO_ROOT) -> dict | str | None:
    """The closure of ONE kind: the study grant's ``kinds.<kind>.closed`` (or the kind's own grant's ``closed``)."""
    if not kind:
        return None
    for path in dict.fromkeys((study.grant, study.grant_of(kind)[0])):
        p = Path(root) / path
        if p.is_file():
            doc = json.loads(p.read_text())
            c = ((doc.get("kinds") or {}).get(kind) or {}).get("closed") or (doc.get("closed") if path != study.grant
                                                                              else None)
            if c:
                return c
    return None


def require_kind_open(study: Study, kind: str | None, root: Path = REPO_ROOT) -> None:
    """Refuse every new execution of a closed KIND (module docstring: PHASES); the study and its other kinds stay
    open, and closeout, retention and reports never call this."""
    c = kind_closure(study, kind, root)
    if c:
        why = c if isinstance(c, str) else f"{c.get('utc')}, {c.get('status') or c.get('decision')}"
        raise AuthorizationError(f"{study.key}'s {kind} kind is CLOSED ({why}); nothing of it is issued or launched, "
                                 "and its remainder funds nothing")


def arm_grant_view(doc: dict, arm: str) -> dict:
    """An arm's own grant inside its kind's grant file (``arm_grants.<arm>``, `write_arm_grant`): a later maintainer
    decision funding one arm of a kind whose file already records another arm's grant. The block is a complete grant
    of that arm alone (its ceiling, caps, terms, bindings and the project cap its decision set); it is read with the
    file's closures (``arms_closed``, ``closed``) so a closed arm stays refused, and its envelope counts that arm's
    runs only (`envelope`). The file's top level -- the earlier grant, its spend and its closures -- is unchanged."""
    b = (doc.get("arm_grants") or {})[arm]
    return {**b, "arms_closed": doc.get("arms_closed") or {}, "closed": doc.get("closed"), "_arm": arm,
            "_grant": f"arm_grants.{arm}"}


def grant(study: Study, root: Path = REPO_ROOT, *, dry_run: bool = False, kind: str | None = None,
          arm: str | None = None) -> dict:
    """The maintainer's grant, read to FUND a session; for a dry run only, the study's proposal in its place.
    ``kind``: the grant that funds that kind (`Study.grant_of`). ``arm``: when the kind's grant file holds that arm's
    own grant (``arm_grants.<arm>``), that grant (`arm_grant_view`); otherwise the file's. A closed study or kind
    refuses (`require_open`, `require_kind_open`)."""
    root = Path(root)
    gpath, ppath = study.grant_of(kind)
    p = root / gpath
    require_kind_open(study, kind, root)
    if p.is_file():
        g = json.loads(p.read_text())
        if g.get("status") != "granted":
            raise AuthorizationError(f"{gpath} is {g.get('status')!r}, not granted")
        require_open(study, root)
        if arm and arm in (g.get("arm_grants") or {}):
            g = arm_grant_view(g, arm)
            if g.get("status") != "granted":
                raise AuthorizationError(f"{gpath} :: arm_grants.{arm} is {g.get('status')!r}, not granted")
        g["_source"] = str(gpath)
        g = with_supplement(study, kind, root, gpath, g)
    elif dry_run and (root / ppath).is_file():
        require_open(study, root)
        g = json.loads((root / ppath).read_text())
        if g.get("status") != "proposed":
            raise AuthorizationError(f"{ppath} is {g.get('status')!r}, not a proposal")
        g["_source"] = str(ppath)
    else:
        raise AuthorizationError(f"no grant at {gpath}: {study.key}{f' {kind}' if kind else ''} is not authorized "
                                 f"(a proposal{' exists' if (root / ppath).is_file() else ' is missing'})")
    missing = [k for k in (PHASE_GRANT_FIELDS if study.formal else GRANT_FIELDS) if g.get(k) in (None, "")]
    if missing or g["study"] != study.key:
        raise AuthorizationError(f"{g['_source']} is not a grant of {study.key} (missing {missing})")
    return g


SUPPLEMENT_SCHEMA = "aadistill.grant_supplement/v1"
#: what a supplement may restate of its base grant: the money and the terms of the kind's next sessions
SUPPLEMENT_TERMS = ("ceiling_usd", "per_session_hard_cap_usd", "teardown_reserve_usd", "kinds", "terms", "hardware",
                    "gpus", "gpu_count_max", "project_cumulative_cap_usd", "scope")


def supplement_paths(gpath: Path, root: Path = REPO_ROOT) -> list[Path]:
    """A grant's named supplements: ``<grant stem>.supplement_<name>.json`` beside it."""
    gpath = Path(gpath)
    return sorted((Path(root) / gpath.parent).glob(f"{gpath.stem}.supplement_*.json"))


def _supplement_problems(study: Study, kind: str | None, doc: dict, want_base: dict) -> list[str]:
    bad = []
    if doc.get("schema") != SUPPLEMENT_SCHEMA or doc.get("status") != "granted":
        bad.append("not a granted supplement")
    if doc.get("study") != study.key or doc.get("kind") != kind:
        bad.append(f"it is {doc.get('study')!r} / {doc.get('kind')!r}'s, not {study.key!r} / {kind!r}'s")
    if doc.get("base_grant") != want_base:
        bad.append(f"it binds {doc.get('base_grant')}, not the base grant as it is ({want_base})")
    if not all(str(doc.get(k) or "").strip() for k in ("name", "decision", "granted_by", "granted_utc")):
        bad.append("it records no name, decision, granter or date")
    try:
        per, ceil = float(doc["per_session_hard_cap_usd"]), float(doc["ceiling_usd"])
        if per > ceil + 1e-9:
            bad.append(f"its per-session cap ${per} exceeds its ceiling ${ceil}")
    except (KeyError, TypeError, ValueError):
        bad.append("it states no per-session cap or ceiling")
    return bad


def supplement_chain(study: Study, kind: str | None, root: Path, gpath: Path) -> list[tuple[Path, dict]]:
    """A grant's supplements as ONE chain, oldest first: the first binds no earlier supplement, each later one binds
    the one before it by path and sha256 (``previous_supplement``: a later maintainer decision on the same kind,
    written over what the previous decision left, never over the base alone). Each must stand on its own
    (`_supplement_problems`: schema, study and kind, the base grant's bytes, a decision, its caps). Refused: a
    supplement that does not stand, two that bind the same predecessor or none, a chain that leaves a file out."""
    found = supplement_paths(gpath, root)
    if not found:
        return []
    want_base = {"path": Path(gpath).as_posix(), "sha256": sha256_file(Path(root) / gpath)}
    docs = {}
    for sp in found:
        rel = sp.relative_to(Path(root)).as_posix()
        doc = json.loads(sp.read_text())
        bad = _supplement_problems(study, kind, doc, want_base)
        if bad:
            raise AuthorizationError(f"{rel} does not stand: {bad}")
        docs[rel] = (sp, doc)
    after: dict = {}
    for rel, (sp, doc) in docs.items():
        prev = doc.get("previous_supplement")
        key = None
        if prev is not None:
            key = prev.get("path")
            if key not in docs or prev.get("sha256") != sha256_file(docs[key][0]):
                raise AuthorizationError(f"{rel} binds {prev}, not a supplement of this grant as it is")
        if key in after:
            raise AuthorizationError(f"{gpath} has {len(found)} supplements that do not form one chain: "
                                     f"{after[key]} and {rel} both follow {key or 'the base grant'}")
        after[key] = rel
    chain, at = [], None
    while at in after:
        at = after[at]
        chain.append(docs[at])
    if len(chain) != len(docs):
        raise AuthorizationError(f"{gpath} has {len(found)} supplements that do not form one chain")
    return chain


def with_supplement(study: Study, kind: str | None, root: Path, gpath: Path, g: dict) -> dict:
    """The grant as its named supplements restate it (later maintainer decisions on the SAME study and kind): the base
    grant file stays as written and keeps funding its own runs' record; each supplement binds it by path and sha256,
    and every supplement after the first binds the one before it (`supplement_chain`); each restates
    `SUPPLEMENT_TERMS` (its own ceiling counts the kind's every run, the earlier ones included: `envelope` reads the
    kind's spend, never a reset), applied in order, the latest last. The latest supplement becomes the grant's
    ``_source`` (an issued artifact binds it, and through the chain the base)."""
    chain = supplement_chain(study, kind, root, gpath)
    if not chain:
        return g
    out = dict(g)
    for _sp, doc in chain:
        out.update({k: doc[k] for k in SUPPLEMENT_TERMS if k in doc})
    sp, doc = chain[-1]
    rel = sp.relative_to(Path(root)).as_posix()
    out.update(decision=doc["decision"], granted_by=doc["granted_by"], _source=rel,
               supplement={"path": rel, "sha256": sha256_file(sp), "name": doc["name"],
                           "decided_on": dict(doc.get("decided_on") or {}),
                           "chain": [d["name"] for _p, d in chain]},
               base_grant={"path": Path(gpath).as_posix(), "sha256": sha256_file(Path(root) / gpath)})
    return out


def write_grant_supplement(study: Study, *, kind: str, name: str, decision: str, granted_by: str,
                           per_session_hard_cap_usd: float, ceiling_usd: float, terms: dict,
                           root: Path = REPO_ROOT, bindings: dict | None = None) -> Path:
    """A named supplement to ``kind``'s grant (`with_supplement`): the base grant read and bound as it is, the latest
    earlier supplement (if any) bound as ``previous_supplement``, the kind's spend so far recorded beside the new
    ceiling (which includes it), the per-session cap and the ceiling set separately. ``terms`` holds the restated
    `SUPPLEMENT_TERMS` other than the two caps; ``bindings``: the records the supplement's decision was made on
    (path -> sha256: ``decided_on``, which a kind's issue check may hold the tree to). Each file is written once."""
    root = Path(root)
    gpath, _ = study.grant_of(kind)
    if not (root / gpath).is_file():
        raise AuthorizationError(f"no grant at {gpath} to supplement")
    dest = root / Path(gpath).parent / f"{Path(gpath).stem}.supplement_{name}.json"
    if dest.exists():
        raise AuthorizationError(f"{dest.relative_to(root).as_posix()} exists; a supplement is written once")
    chain = supplement_chain(study, kind, root, gpath)
    base = grant(study, root, kind=kind)
    sp = spent(study, root, kind)
    if sp["unknown"]:
        raise AuthorizationError(f"runs {sp['unknown']} record no closeout cost; reconcile them first")
    if float(per_session_hard_cap_usd) > float(ceiling_usd) + 1e-9:
        raise AuthorizationError("a per-session cap above the ceiling")
    if float(ceiling_usd) - sp["sessions_usd"] < float(per_session_hard_cap_usd) - 1e-9:
        raise AuthorizationError(f"the ceiling ${ceiling_usd} less the kind's ${sp['sessions_usd']} spent cannot fund one "
                                 f"session at ${per_session_hard_cap_usd}")
    bad = [k for k in terms if k not in SUPPLEMENT_TERMS or k in ("ceiling_usd", "per_session_hard_cap_usd")]
    if bad:
        raise AuthorizationError(f"a supplement restates only {SUPPLEMENT_TERMS}; not {bad}")
    prev = None
    if chain:
        lp = chain[-1][0]
        prev = {"path": lp.relative_to(root).as_posix(), "sha256": sha256_file(lp)}
    doc = {"schema": SUPPLEMENT_SCHEMA, "name": name, "study": study.key, "kind": kind, "status": "granted",
           "decision": decision, "granted_by": granted_by,
           "granted_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
           "base_grant": {"path": Path(gpath).as_posix(), "sha256": sha256_file(root / gpath)},
           **({"previous_supplement": prev} if prev else {}),
           "base_terms": {k: base.get(k) for k in ("ceiling_usd", "per_session_hard_cap_usd", "teardown_reserve_usd")},
           "per_session_hard_cap_usd": round(float(per_session_hard_cap_usd), 4),
           "ceiling_usd": round(float(ceiling_usd), 4),
           "spent_at_supplement": {"usd": sp["sessions_usd"], "runs": sp["runs"],
                                   "rule": "the ceiling includes it: the kind's envelope keeps counting every run"},
           **terms, "decided_on": dict(bindings or {}), "granted_at_commit": git_head(root),
           "authorizes": (f"{study.key}'s {kind} only, the base grant's scope as restated here: one session at most "
                          "per_session_hard_cap_usd, every session of the kind inside ceiling_usd (its earlier spend "
                          "included) and the project cap; one-use artifacts from `issue`")}
    dest.write_text(json.dumps(doc, indent=1) + "\n")
    return dest


def run_kind(auth: dict) -> str | None:
    return (auth.get("stage_conditions") or {}).get("kind")


def spent(study: Study, root: Path = REPO_ROOT, kind: str | None = None, arm: str | None = None,
          exclude_arms: tuple = ()) -> dict:
    """Every session of this study funded by the grant that funds ``kind`` (module docstring: PHASES): a kind with a
    grant of its own counts its own runs only; the study's grant counts every run of the other kinds. ``arm``: an arm's
    own grant (`arm_grant_view`) counts only the runs whose artifact names that arm; ``exclude_arms``: the file's
    top-level grant leaves out the runs of the arms an ``arm_grants`` entry funds, whose spend is theirs. Each run is
    its closeout's all-in cost, or an unknown."""
    root = Path(root)
    own = {k for k, _g, _p in study.kind_grants}
    total, runs, unknown = 0.0, [], []
    for d in sorted((root / study.logs / "runs").glob("*")):
        a = d / "governance/authorization.json"
        doc = json.loads(a.read_text()) if a.is_file() else {}
        if doc.get("plan_id") != study.plan_id:
            continue
        k = run_kind(doc)
        if (k != kind) if kind in own else (k in own):
            continue
        if arm is not None and (doc.get("stage_conditions") or {}).get("arm") != arm:
            continue
        if (doc.get("stage_conditions") or {}).get("arm") in exclude_arms:
            continue
        out, sess = d / "closeout/outcome.json", d / "runtime/session.json"
        doc = json.loads(out.read_text()) if out.is_file() else {}
        usd = (doc.get("money") or {}).get("all_in_usd")
        created = (doc.get("provider_resource_created") if out.is_file() else
                   json.loads(sess.read_text()).get("provider_resource_created") if sess.is_file() else False)
        if usd is None and not created:
            usd = 0.0
        if usd is None:
            unknown.append(d.name)
            continue
        total += float(usd)
        runs.append({"run_id": d.name, "usd": float(usd)})
    return {"sessions_usd": round(total, 4), "runs": runs, "unknown": unknown}


def envelope(study: Study, g: dict, root: Path = REPO_ROOT, kind: str | None = None) -> dict:
    """The grant's ceiling, what its runs spent and what it leaves; an arm's own grant counts that arm's runs only, and
    the file's top-level grant every run but those of the arms with a grant of their own (``arm_grants``)."""
    s = spent(study, root, kind, arm=g.get("_arm"),
              exclude_arms=() if g.get("_arm") else tuple(g.get("arm_grants") or {}))
    if s["unknown"]:
        raise AuthorizationError(f"runs {s['unknown']} created provider resources and record no closeout cost; "
                                 "reconcile them before anything else is funded")
    ceiling = float(g["ceiling_usd"])
    return {"ceiling_usd": ceiling, "spent_usd": s["sessions_usd"], "remaining_usd": round(ceiling - s["sessions_usd"], 4),
            "runs": s["runs"]}


def provider_snapshot() -> dict:
    """The provider's billing and account, read now (read-only, $0); an unreadable one refuses."""
    from stages.calibration_volume import mixed_governance as MG
    try:
        return MG.provider_snapshot()
    except Exception as exc:  # noqa: BLE001 -- any failed read is an unknown position
        raise AuthorizationError(f"the provider could not be read ({type(exc).__name__}: {exc}); "
                                 "an unknown position funds nothing") from exc


def live_position(root: Path = REPO_ROOT, *, snapshot: dict | None = None, expect_pods: tuple = ()) -> dict:
    """`project_position.position` on the provider now (fail closed; module docstring). ``expect_pods``: pods the
    caller expects live beside its own -- a concurrent kind's other ACTIVE sessions' pods (`Launch.
    accounted_resources`), whose caps and reserves that kind's own gate holds against this remainder; any other
    live or unposted pod still refuses."""
    from shared import project_position as PP
    snap = snapshot if snapshot is not None else provider_snapshot()
    pos = PP.position(Path(root), snapshot=snap, expect_pods=tuple(expect_pods))
    keep = ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd", "project_remaining_usd",
            "account_pods", "account_volumes", "balance_usd", "spend_per_hour", "rule")
    return {**{k: pos.get(k) for k in keep}, "unposted_sessions": len(pos["unposted_sessions"]),
            "campaign_unposted": len(pos["campaign_subruns"]["unposted"]),
            "campaign_teardown_confirmed_by": pos["campaign_subruns"].get("teardown_confirmed_by")}


def funding_problems(hard_cap_usd: float, g: dict, env: dict, pos: dict) -> list[str]:
    """Why a session at `hard_cap_usd` cannot be funded; empty when it can."""
    bad = []
    if hard_cap_usd > float(g["per_session_hard_cap_usd"]) + 1e-9:
        bad.append(f"${hard_cap_usd} exceeds the grant's per-session hard cap ${g['per_session_hard_cap_usd']}")
    if hard_cap_usd > env["remaining_usd"] + 1e-9:
        bad.append(f"${hard_cap_usd} exceeds the ${env['remaining_usd']} the grant's envelope leaves")
    if abs(float(pos["project_cap_usd"]) - float(g["project_cumulative_cap_usd"])) > 1e-9:
        bad.append(f"the project cap is ${pos['project_cap_usd']}, the grant was written under "
                   f"${g['project_cumulative_cap_usd']}: a new maintainer decision, not an inference")
    if hard_cap_usd > float(pos["project_remaining_usd"]) + 1e-9:
        bad.append(f"${hard_cap_usd} does not fit the ${pos['project_remaining_usd']} the ${pos['project_cap_usd']} "
                   "project cap leaves as the provider bills it now")
    if float(pos.get("balance_usd") or 0.0) < hard_cap_usd:
        bad.append(f"the provider account holds ${pos.get('balance_usd')}, less than the ${hard_cap_usd} hard cap")
    return bad


def issue(study: Study, run_id: str, *, expected_usd: float, hard_cap_usd: float, root: Path = REPO_ROOT,
          snapshot: dict | None = None, dry_run: bool = False, out: Path | None = None, note: str = "",
          kind: str | None = None, conditions: dict | None = None, expect_pods: tuple = ()) -> Path:
    """Write the one-use authorization for `run_id` after every funding check (module docstring).
    A dry run reads the proposal, writes to `out` only (never the run directory) and marks the artifact.
    ``kind`` names the session kind (a formal study's; an engineering study has one); ``conditions``
    are the kind's own bound facts (the inputs it reads, by sha256), written beside the funding ones."""
    root = Path(root)
    kind = kind or study.kinds[0]
    if kind not in study.kinds:
        raise AuthorizationError(f"{kind!r} is not a session kind of {study.key} ({list(study.kinds)})")
    g = grant(study, root, dry_run=dry_run, kind=kind, arm=(conditions or {}).get("arm") or None)
    ident = identity_hash(study, root)
    if g.get("study_identity_sha256") not in (None, ident):
        raise AuthorizationError(f"the grant names study identity {g['study_identity_sha256'][:12]}, not {ident[:12]}")
    env = envelope(study, g, root, kind)
    pos = live_position(root, snapshot=snapshot, expect_pods=expect_pods)
    bad = funding_problems(hard_cap_usd, g, env, pos)
    if bad:
        raise AuthorizationError(f"{study.key} at ${hard_cap_usd} is not fundable: {bad}")
    if dry_run:
        if out is None:
            raise AuthorizationError("a dry-run artifact needs an explicit out path outside the run directory")
        path = Path(out)
        if (root / study.logs / "runs") in path.resolve().parents:
            raise AuthorizationError("a dry-run artifact never lands in the study's run directory")
    else:
        path = Path(out) if out is not None else root / study.authorization_path(run_id)
        if (root / study.run_dir(run_id)).exists():
            raise AuthorizationError(f"{study.run_dir(run_id)} exists; one artifact per run, never re-issued")
    if path.exists():
        raise AuthorizationError(f"{path} exists; one artifact per run, never re-issued")
    files = harness_files(study, root)
    harness = harness_source_digest(root, files=files)
    auth = SpendAuthorization(
        authorization_id=f"{study.plan_id}.{run_id}", granted_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        granted_by=g["granted_by"], plan_id=study.plan_id, plan_hash=ident,
        expected_usd=round(expected_usd, 4), hard_cap_usd=round(hard_cap_usd, 4), authorized_stages=(),
        stage_conditions={**{k: str(v) for k, v in (conditions or {}).items()},
                          "kind": kind, "study": study.key, "dry_run": "true" if dry_run else "false",
                          "grant": g["_source"], "grant_sha256": sha256_file(root / g["_source"]),
                          **({"gpus": json.dumps(g["gpus"], sort_keys=True), "gpu_count_max": str(g["gpu_count_max"])}
                             if study.formal else
                             {"gpu": g["gpu"], "max_price_usd_per_hour": str(g["max_price_usd_per_hour"])}),
                          "envelope": json.dumps(env), "live_position": json.dumps(pos, default=str)},
        scope_note=note or g.get("scope", ""), authorized_session_commit=None,
        harness_source_digest=harness["digest"], harness_source_files=files,
        per_launch_hard_usd=round(hard_cap_usd, 4), provenance_commit=git_head(root), action_policy=study.policy(kind))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(auth.as_dict(), indent=1) + "\n")
    load_authorization(study, path, allow_dry_run=dry_run).require_plan(ident)
    return path


# ---- the session ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Launch:
    """What one study's session runs, and on what."""
    session_kind: str                         #: setup's authorization branch (autoinit_preflight_setup.sh)
    authorization: type                       #: the study's EngineeringAuthorization subclass, which that branch loads
    teacher_model: str
    teacher_revision: str
    driver: str                               #: the pod-side driver, repo-relative
    validation_minutes: float                 #: the driver's bound (the forecast's conservative hours)
    setup_minutes: float = 25.0
    disk_gb: int = 120
    driver_args: Callable[[Any], str] = lambda args: ""
    relay_inputs: tuple = ()
    local_assets: tuple = ()
    contingency_fraction: float = 0.25
    verdict: Callable[[Path], dict] | None = None   #: re-derives the driver's report from its evidence
    artifact_spec: str = ""                   #: what the collector archives at teardown (configs/...)
    #: the artifact's ``stage_conditions.kind`` this launch runs (a formal study's session kind)
    kind: str = "engineering_validation"
    description: str = ""
    #: a formal session's own driver command line (ctx, plan) -> shell; default: the validation driver's
    command: Callable[[Any, Any], str] | None = None
    #: further $0 gates before the create (the volume's identity, the kind's bound inputs, ...)
    extra_prechecks: tuple = ()
    #: on_poll / products_secured: a formal session secures its finished products as they complete
    on_poll: Callable | None = None
    products_secured: Callable | None = None
    setup_env: dict = field(default_factory=dict)
    #: May this session run on the drawn host? ``(image_digest, *, scr) -> (ok, why)``, given to the runner as its
    #: ``host_admission`` (called after the image identity, BEFORE setup; a refusal is a redraw) with ``scr`` the
    #: session's own directory (where the runner writes ``pod_id``). None admits every host.
    host_admission: Callable | None = None
    teardown_note: str = ("delete the pod, verify from the provider that it is gone, STOP; nothing is kept "
                          "on the provider: the validation's weights are scratch")
    #: the study's own completion check, run by `closeout` on the dev box once the session's outcome (money, teardown,
    #: reconciliation) is written -- the formal launch's closeout and a manual one alike: ``(run_id, scr) -> record``
    #: with a ``status``; the record joins the outcome as ``study_completion``. A failure is recorded, never raised.
    completion_check: Callable[[str, Path], dict] | None = None
    #: provider resources the account may hold beside this session's pod and the recorded volumes: () by default; a
    #: concurrent kind's other ACTIVE sessions' pods (`depth_merge.concurrent_sessions.accounted_pods`), read when the runner
    #: checks the account before its create
    accounted_resources: Callable[[], tuple] | None = None

    def audit(self) -> str:
        return f"{self.session_kind}_engineering" if self.kind == "engineering_validation" else self.session_kind

    def status(self) -> str:
        return f"/workspace/{self.session_kind}.status"


def evidence_dir(launch: Launch, run_id: str) -> str:
    return f"{POD_REPO}/artifacts/audit/{launch.audit()}/{run_id}"


def store(ctx) -> Path:
    return Path(ctx.args.scr) / "store"


def _scp(ctx, remote: str, dest: Path, *, limit_s: float = 900) -> int:
    cmd = ["timeout", f"{int(limit_s)}s", "scp", "-P", str(ctx.target.port), "-o", "StrictHostKeyChecking=no",
           "-o", "UserKnownHostsFile=/dev/null", f"root@{ctx.host}:{remote}", str(dest)]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=limit_s + 30).returncode
    except subprocess.TimeoutExpired:
        return 124


def secure_evidence(launch: Launch):
    """on_poll: once the driver's report exists on the pod, its evidence directory is tarred there,
    hashed, pulled into ``<scr>/store`` and re-hashed here. Idempotent; never raises."""
    def on_poll(ctx) -> None:
        try:
            if ctx.target is None:
                return
            store(ctx).mkdir(parents=True, exist_ok=True)
            if (ctx.evidence.get("evidence_secured") or {}).get("ok"):
                _scp(ctx, launch.status(), store(ctx) / "driver.status", limit_s=120)
                return
            ev = evidence_dir(launch, ctx.args.run_id)
            tgz = f"{ev}.{EVIDENCE_ARCHIVE}"
            res = ctx.target.run(f"test -f {ev}/{REPORT} && tar czf {tgz} -C {ev} . && sha256sum {tgz} | cut -d' ' -f1",
                                 timeout=600)
            digest = (getattr(res, "stdout", "") or "").strip().splitlines()
            _scp(ctx, launch.status(), store(ctx) / "driver.status", limit_s=120)
            if getattr(res, "returncode", 1) != 0 or not digest or len(digest[-1]) != 64:
                return
            dest = store(ctx) / EVIDENCE_ARCHIVE
            rc = _scp(ctx, tgz, dest)
            ok = dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest[-1]
            if ok:
                dest.with_suffix(".sha256").write_text(digest[-1] + "\n")
            ctx.evidence["evidence_secured"] = {"ok": ok, "sha256": digest[-1], "rc": rc}
            ctx.say(f"evidence {'SECURED' if ok else 'fetch incomplete'} ({digest[-1][:12]})")
        except Exception as exc:  # noqa: BLE001
            ctx.evidence.setdefault("secure_errors", []).append(repr(exc)[:300])
    return on_poll


def evidence_secured(launch: Launch):
    def products_secured(ctx, *_a, **_k) -> tuple[bool, str]:
        secure_evidence(launch)(ctx)
        sec = ctx.evidence.get("evidence_secured") or {}
        return (bool(sec.get("ok")), "the validation's evidence is secured off-pod" if sec.get("ok")
                else "the validation's evidence is not secured off-pod")
    return products_secured


def all_in(plan, price_per_hour: float, disk_gb: float, cap_usd: float | None = None) -> dict:
    """The most a session can bill: GPU and container disk from the create to the hard deadline plus
    the watchdog's time to act, ceiled to the closeout's quantum (`h1_generation_launch.all_in`)."""
    minutes = plan.hard_terminate_minutes + TERMINATION_MINUTES
    disk_per_hour = disk_gb * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    out = {"billable_minutes": round(minutes, 3), "price_per_hour": price_per_hour, "container_disk_gb": disk_gb,
           "gpu_usd": round(minutes / 60 * price_per_hour, 4), "disk_usd": round(minutes / 60 * disk_per_hour, 4),
           "all_in_usd": math.ceil(minutes / 60 * (price_per_hour + disk_per_hour) * 1e4) / 1e4}
    if cap_usd is not None:
        out["highest_price_inside_cap"] = math.floor((cap_usd * 60 / minutes - disk_per_hour) * 100) / 100
    return out


def prechecks(study: Study, launch: Launch, root: Path = REPO_ROOT) -> tuple:
    """The session's own gates, each read at $0 before the create."""
    def the_study_is_open(ctx) -> tuple[bool, str]:
        try:
            require_open(study, root)
            require_kind_open(study, launch.kind, root)
        except AuthorizationError as exc:
            return False, str(exc)
        return True, f"{study.key} and its {launch.kind} kind are open"

    def the_artifact_is_this_studys_and_unused(ctx) -> tuple[bool, str]:
        sc = ctx.auth.stage_conditions or {}
        if ctx.auth.plan_id != study.plan_id or sc.get("study") != study.key:
            return False, f"the artifact funds {sc.get('study')} / {ctx.auth.plan_id}, not {study.key}"
        if sc.get("kind") != launch.kind:
            return False, f"the artifact funds a {sc.get('kind')!r} session, not this launch's {launch.kind!r}"
        if sc.get("dry_run") != "false" and not getattr(ctx.args, "dry_run", False):
            return False, "a dry-run artifact funds nothing and creates nothing"
        #: ONE USE: any earlier launch of this run -- one that created a pod, or one refused at $0 -- left a
        #: session record, and consumed the artifact (P12.1); a retry is a new run id with a fresh artifact
        rd = Path(root) / study.run_dir(ctx.args.run_id)
        if not getattr(ctx.args, "dry_run", False) and (
                (rd / "closeout/outcome.json").is_file() or (rd / "runtime/session.json").is_file()):
            return False, f"run {ctx.args.run_id} has already used its artifact; a retry is a new run and a new artifact"
        return True, f"a {study.key} {launch.kind} artifact, unused"

    def the_gpu_and_price_are_the_grants(ctx) -> tuple[bool, str]:
        sc = ctx.auth.stage_conditions or {}
        if study.formal:
            allowed, n = json.loads(sc.get("gpus") or "{}"), int(getattr(ctx.args, "gpu_count", 1) or 1)
            if ctx.args.gpu not in allowed:
                return False, f"--gpu {ctx.args.gpu!r} is not one of the granted {sorted(allowed)}"
            if n > int(sc.get("gpu_count_max") or 1):
                return False, f"--gpu-count {n} exceeds the granted {sc.get('gpu_count_max')} GPUs per pod"
            if float(ctx.args.max_price) > float(allowed[ctx.args.gpu]) * n + 1e-9:
                return False, (f"--max-price ${ctx.args.max_price}/h exceeds the granted ${allowed[ctx.args.gpu]}/h per "
                               f"GPU x {n}")
            return True, f"{n} x {ctx.args.gpu} at no more than ${ctx.args.max_price}/h for the pod, as granted"
        if ctx.args.gpu != sc.get("gpu"):
            return False, f"--gpu {ctx.args.gpu!r} is not the granted {sc.get('gpu')!r}"
        if float(ctx.args.max_price) > float(sc.get("max_price_usd_per_hour") or 0) + 1e-9:
            return False, f"--max-price ${ctx.args.max_price}/h exceeds the granted ${sc.get('max_price_usd_per_hour')}/h"
        return True, f"{ctx.args.gpu} at no more than ${ctx.args.max_price}/h, as granted"

    def the_study_identity_is_the_authorized_one(ctx) -> tuple[bool, str]:
        got = identity_hash(study, root)
        return (got == ctx.auth.plan_hash, f"study identity {got[:12]} is the authorized one" if got == ctx.auth.plan_hash
                else f"the study identity on disk is {got[:12]}, not the authorized {ctx.auth.plan_hash[:12]}")

    def bound_files_are_in_the_session_commit(ctx) -> tuple[bool, str]:
        bad = []
        for f in identity(study, root)["files"]:
            blob = subprocess.run(["git", "show", f"{ctx.args.session_commit}:{f['path']}"], cwd=root,
                                  capture_output=True)
            if blob.returncode != 0 or hashlib.sha256(blob.stdout).hexdigest() != f["sha256"]:
                bad.append(f["path"])
        return (not bad, "every bound file is in the session commit" if not bad
                else f"not in the session commit as bound: {bad[:4]}")

    def all_in_within_cap(ctx) -> tuple[bool, str]:
        if ctx.plan is None:
            return False, "no priced plan to bound"
        b = all_in(ctx.plan, ctx.args.max_price, ctx.args.disk_gb, ctx.auth.hard_cap_usd)
        ctx.evidence["all_in_bound"] = b
        if b["all_in_usd"] > ctx.auth.hard_cap_usd:
            return False, (f"all-in ${b['all_in_usd']:.4f} over {b['billable_minutes']} min at ${ctx.args.max_price}/h "
                           f"exceeds the authorized ${ctx.auth.hard_cap_usd:.2f}; it fits at "
                           f"${b['highest_price_inside_cap']}/h or less. The cap is not raised and the run not shrunk")
        return True, f"all-in ${b['all_in_usd']:.4f} over {b['billable_minutes']} min, inside ${ctx.auth.hard_cap_usd:.2f}"

    def the_project_cap_holds_now(ctx, snapshot: dict | None = None) -> tuple[bool, str]:
        try:
            g = grant(study, root, dry_run=getattr(ctx.args, "dry_run", False), kind=launch.kind,
                      arm=(ctx.auth.stage_conditions or {}).get("arm") or None)
            env = envelope(study, g, root, launch.kind)
            pos = live_position(root, snapshot=snapshot, expect_pods=tuple(
                launch.accounted_resources() if launch.accounted_resources is not None else ()))
        except AuthorizationError as exc:
            return False, str(exc)
        ctx.evidence["live_position"] = pos
        ctx.evidence["envelope"] = env
        bad = funding_problems(ctx.auth.hard_cap_usd, g, env, pos)
        return (not bad, f"${ctx.auth.hard_cap_usd:.2f} inside the envelope (${env['remaining_usd']}) and the "
                f"${pos['project_remaining_usd']} the project cap leaves now" if not bad else "; ".join(bad))

    def the_storage_is_the_kinds(ctx) -> tuple[bool, str]:
        """Storage is its own authorization boundary (AGENTS.md P8.5): the Container Disk is at most the kind's own
        (``launch.disk_gb``, what its quote and all-in bound were priced at), whatever room the cap leaves, and no
        network volume is attached unless the authorization names it (``stage_conditions.network_volume_id``)."""
        want = int(getattr(ctx.args, "disk_gb", 0) or 0)
        vol = str(getattr(ctx.args, "network_volume_id", "") or "").strip()
        named = str(((getattr(ctx.auth, "stage_conditions", None) or {}) if ctx.auth else {}).get("network_volume_id")
                    or "")
        bad = []
        if want > int(launch.disk_gb):
            bad.append(f"--disk-gb {want} exceeds the kind's Container Disk of {launch.disk_gb} GB: a larger disk needs "
                       "the maintainer's approval, not room under the cap")
        if vol and vol != named:
            bad.append(f"--network-volume-id {vol} is not named by the authorization: no network volume is attached "
                       "without the maintainer's approval")
        if isinstance(getattr(ctx, "evidence", None), dict):
            ctx.evidence["storage"] = {"container_disk_gb": want, "kind_container_disk_gb": int(launch.disk_gb),
                                       "network_volume_id": vol or None}
        return (not bad, "; ".join(bad) if bad else f"Container Disk {want} GB of the kind's {launch.disk_gb} GB; no "
                                                    f"network volume{' but the authorized ' + vol if vol else ''}")

    return (the_study_is_open, the_artifact_is_this_studys_and_unused, the_gpu_and_price_are_the_grants,
            all_in_within_cap, the_storage_is_the_kinds, the_study_identity_is_the_authorized_one,
            bound_files_are_in_the_session_commit, the_project_cap_holds_now, *launch.extra_prechecks)


def owned_volumes(root: Path = REPO_ROOT) -> tuple[str, ...]:
    """The network volumes live records own: the only resources the account may hold beside this
    session's pod (the project position refuses any other)."""
    from stages.calibration_volume import mixed_governance as MG
    return tuple(v["volume"] for v in MG.volume_records(Path(root)) if v["deleted"] is None)


def session_spec(study: Study, launch: Launch, args, root: Path = REPO_ROOT):
    """The session on the shared runner (module docstring)."""
    from aadistill.infrastructure.budget import Phase
    from aadistill.infrastructure.session import (ArtifactPolicy, BudgetSpec, ExecutionCommands, MarkerPolicy,
                                                  SessionSpec, SetupManifest, TeardownPolicy)
    from shared.deployment import deployment_commands

    status, ev = launch.status(), evidence_dir(launch, args.run_id)
    work = f"/workspace/{launch.session_kind}_work"

    def default_command(ctx, plan) -> str:
        py = (f"cd {POD_REPO} && HF_HUB_OFFLINE=1 PYTHONPATH={POD_REPO}/src:{POD_REPO}/scripts:"
              f"{POD_REPO}/scripts/stages/stage-1 /opt/train/bin/python")
        cmd = (f"{launch.driver} --run-id {ctx.args.run_id} --out {ev} --work {work} --status {status} "
               f"--device cuda:0 --vllm-python /opt/vllm/bin/python {launch.driver_args(ctx.args)}").strip()
        #: the driver writes its own terminal marker; one that dies before it gets RUN_FAILED
        return (f"mkdir -p {ev} {work} && {py} {cmd}; "
                f"grep -qE 'MARKER:(ALL_DONE|RUN_FAILED)' {status} || "
                f"echo \"$(date -u +%Y-%m-%dT%H:%M:%SZ) MARKER:RUN_FAILED\" >> {status}")

    driver_command = launch.command or default_command
    f = 1.0 + launch.contingency_fraction
    return SessionSpec(
        session_id=f"{launch.session_kind}-engineering" if launch.kind == "engineering_validation" else
        f"{launch.session_kind}-{launch.kind}",
        schema=f"{study.wire_schema.rsplit('/', 1)[0]}_session/v1",
        description=launch.description or f"{study.key}: the engineering validation (never formal)",
        authorization_path=str(study.authorization_path(args.run_id)),
        #: the bound classmethod itself for a launch (its class is what setup's branch must load); a dry run
        #: alone may read a dry-run artifact
        authorization_loader=(partial(launch.authorization.load, allow_dry_run=True) if getattr(args, "dry_run", False)
                              else launch.authorization.load),
        commands=ExecutionCommands(watchdog="scripts/shared/pod/watchdog.py",
                                   setup_script="scripts/shared/pod/autoinit_preflight_setup.sh",
                                   artifact_collector="scripts/shared/pod/collect_artifacts.py", **deployment_commands()),
        plan_id=study.plan_id, plan_hash=identity_hash(study, root),
        budget=BudgetSpec(
            arms=0, steps_per_arm=0, step_seconds=1.0, step_source="unused: the validation is one phase (arms=0)",
            below_floor_reason="no arm-level steps; the validation is priced as one phase",
            setup_minutes=launch.setup_minutes, transfer_minutes=5.0,
            other_phases=(Phase(f"{study.key}_validation" if launch.kind == "engineering_validation"
                                else f"{study.key}_{launch.kind}", launch.validation_minutes),),
            contingency_fraction=launch.contingency_fraction,
            soft_stop_reserves=(Phase("closeout_and_teardown", round(f * 10.0, 2)),),
            artifact_recovery_reserve_minutes=10.0,
            account_balance_required_usd=lambda plan: plan.hard_terminate_usd,
            accounted_provider_resources=lambda: owned_volumes(root) + tuple(
                launch.accounted_resources() if launch.accounted_resources is not None else ())),
        setup=SetupManifest(
            env={"SESSION_KIND": launch.session_kind, "TEACHER_MODEL": launch.teacher_model, **launch.setup_env},
            required_env=("SESSION_COMMIT", "BUNDLE_NAME", "SESSION_STATUS", "SESSION_KIND", "TEACHER_REVISION",
                          "TEACHER_MODEL"),
            #: no TESTS_OK: no repository suite on the paid pod (P8.2.1); no ROPE_OK: it checks C1-lineage
            #: checkpoints' RoPE base, which no input of this session is
            setup_markers=("ENV_READY", "REPO_READY", "ASSETS_STAGED", "TRAIN_ENV", "VLLM_READY", "TEACHER_READY",
                           "AUTHORIZATION_OK", "SETUP_DONE"),
            local_assets=launch.local_assets, relay_inputs=launch.relay_inputs,
            teacher_revision=launch.teacher_revision, uv_max_seconds=1500, tests_max_seconds=600),
        driver_command=driver_command, driver_job_id=f"{launch.session_kind}_driver", status_path=status,
        run_log_path=f"/workspace/{launch.session_kind}_run.log",
        markers=MarkerPolicy(success="ALL_DONE", failure=("RUN_FAILED",), products_eligible=lambda t, s: True,
                             failure_note=("the validation keeps no weights; its evidence is pulled on every poll"
                                           if not study.formal else "finished work is on the network volume as it "
                                           "completes and its evidence is pulled on every poll")),
        artifacts=ArtifactPolicy(audit_dirname=launch.audit(), evidence_filename=REPORT,
                                 archive_basename=launch.audit(),
                                 spec_success=launch.artifact_spec, spec_failed=launch.artifact_spec,
                                 report_names=(), on_poll=launch.on_poll or secure_evidence(launch),
                                 products_secured=launch.products_secured or evidence_secured(launch)),
        teardown=TeardownPolicy(note=launch.teardown_note),
        precheck=prechecks(study, launch, root),
        host_admission=_admission(launch, args),
    )


def _admission(launch: Launch, args):
    """The launch's host admission bound to the session's directory; without one (a pricing spec, which never
    reaches a host) it refuses rather than admitting unread."""
    if launch.host_admission is None:
        return None
    scr = getattr(args, "scr", None)
    if not scr:
        return lambda _digest: (False, "no session directory: the host admission cannot read the drawn pod")
    return partial(launch.host_admission, scr=Path(scr))


# ---- closeout --------------------------------------------------------------------------------------------------

def closeout(study: Study, launch: Launch, run_id: str, scr: Path, *, root: Path = REPO_ROOT, reconcile=None,
             disk_gb: float | None = None) -> dict:
    """The run's outcome on the dev box: the driver's terminal marker, the secured evidence archive
    re-hashed and its verdict RE-DERIVED from the files it holds (`Launch.verdict`), money (GPU from
    the session record plus container disk) and a fresh provider reconciliation. Writes
    ``runs/<run_id>/closeout/outcome.json``, whose ``money.all_in_usd`` the envelope reads."""
    root, st = Path(root), Path(scr) / "store"
    disk_gb = launch.disk_gb if disk_gb is None else disk_gb
    tgz = st / EVIDENCE_ARCHIVE
    evidence, rederived = None, None
    if tgz.is_file():
        got = hashlib.sha256(tgz.read_bytes()).hexdigest()
        want = tgz.with_suffix(".sha256")
        evidence = {"path": str(tgz), "sha256": got, "bytes": tgz.stat().st_size,
                    "verified": want.is_file() and want.read_text().strip() == got}
        if evidence["verified"] and launch.verdict is not None:
            with tempfile.TemporaryDirectory() as tmp:
                with tarfile.open(tgz) as t:
                    t.extractall(tmp, filter="data")
                pod = json.loads((Path(tmp) / REPORT).read_text()) if (Path(tmp) / REPORT).is_file() else {}
                again = launch.verdict(Path(tmp))
                rederived = {"passed": bool(again.get("passed")),
                             "checks": {k: v.get("status") for k, v in (again.get("checks") or {}).items()},
                             "agrees_with_the_pod": (again.get("passed") == pod.get("passed") and
                                                     {k: v.get("status") for k, v in (again.get("checks") or {}).items()}
                                                     == {k: v.get("status") for k, v in (pod.get("checks") or {}).items()})}
    status = (st / "driver.status").read_text() if (st / "driver.status").is_file() else ""
    terminal = "ALL_DONE" if "MARKER:ALL_DONE" in status else "RUN_FAILED" if "MARKER:RUN_FAILED" in status else None
    sess_p = root / study.run_dir(run_id) / "runtime/session.json"
    sess = json.loads(sess_p.read_text()) if sess_p.is_file() else {}
    if reconcile is None:
        from aadistill.infrastructure.provider import RunPodProvider, read_api_key, reconcile_account
        reconcile = lambda: reconcile_account(  # noqa: E731
            RunPodProvider(read_api_key(str(Path("~/.runpod/config.toml").expanduser()))), owned_volumes(root))
    rec = reconcile()
    cost = sess.get("cost") or {}
    gpu, minutes = float(cost.get("actual_usd") or 0.0), float(cost.get("elapsed_minutes") or 0.0)
    disk = disk_gb * DISK_USD_PER_GB_MONTH * minutes / (60 * 24 * 30.4375)
    #: a create whose answer named no pod on an unreadable account (SessionRunner.create) is an unknown resource, not $0
    created = bool(sess.get("provider_resource_created") or sess.get("provider_state_unknown"))
    #: only a kind with a verdict (an engineering check) re-derives one; for every other kind the field is None,
    #: never False: no validator ran, and records written before 2026-11-11 carry a by-construction False there
    passed = (bool(terminal == "ALL_DONE" and rederived and rederived["passed"] and rederived["agrees_with_the_pod"])
              if launch.verdict is not None else None)
    # a kind that secures its products on every poll (no evidence archive, no verdict) is complete when
    # the launcher recorded them secured off-pod and the driver finished
    products = sess.get("required_products_secured") if launch.verdict is None and launch.products_secured else None
    secured = bool(products and products.get("ok") is True and terminal == "ALL_DONE")
    out = {"schema": f"{study.wire_schema.rsplit('/', 1)[0]}_outcome/v1", "run_id": run_id, "study": study.key,
           "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "status": ("COMPLETE" if ((evidence and evidence["verified"]) or secured) and sess.get("provider_confirms_gone")
                      else "INCOMPLETE"),
           "validation_passed": passed,
           "validation": ("the driver's verdict re-derived from the evidence archive" if launch.verdict is not None
                          else "not applicable: this kind defines no verdict (Launch.verdict is None); completion is "
                               "status, from the secured products or the verified evidence"),
           "products_secured": products, "terminal": terminal, "runner_terminal": sess.get("terminal"),
           "provider_resource_created": created, "evidence": evidence, "verdict_rederived": rederived,
           # a created resource whose session recorded no teardown cost (a blocked gate retains the pod) is an
           # unknown, never $0: spent() then refuses every later issue until the run is reconciled
           "money": {"all_in_usd": (math.ceil((gpu + disk) * 1e4) / 1e4 if sess.get("cost") else None) if created
                     else 0.0, "gpu_usd": gpu,
                     "disk_usd": round(disk, 4), "elapsed_minutes": minutes, "price_per_hour": cost.get("price_per_hour"),
                     "authorized_usd": cost.get("authorized_usd"),
                     "_basis": (f"GPU actual from runtime/session.json :: cost plus container disk at "
                                f"${DISK_USD_PER_GB_MONTH}/GB-month over the elapsed minutes ({disk_gb:g} GB)")},
           "provider_confirms_gone": sess.get("provider_confirms_gone"), "provider_reconciliation_after": rec,
           "kind": launch.kind, "scientific_use": "formal" in study.claims_of(launch.kind), "authorizes": "nothing"}
    dest = root / study.run_dir(run_id) / "closeout/outcome.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, default=str) + "\n")
    if launch.completion_check is not None:
        #: after the money and teardown record is on disk, so a failing check can never lose it
        try:
            out["study_completion"] = launch.completion_check(run_id, Path(scr))
        except Exception as exc:  # noqa: BLE001
            out["study_completion"] = {"status": "INCOMPLETE", "error": f"{type(exc).__name__}: {str(exc)[:1500]}"}
        dest.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


# ---- the launcher's command line --------------------------------------------------------------------------------

def build_parser(description: str, *, gpu: str):
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--scr", required=True)
    ap.add_argument("--session-commit", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--image", default="runpod/pytorch:1.1.0-cu1300-torch291-ubuntu2404")
    ap.add_argument("--gpu", default=gpu)
    ap.add_argument("--max-price", type=float, default=None)
    ap.add_argument("--disk-gb", type=int, default=120)
    ap.add_argument("--token-src", default=str(Path("~/.cache/huggingface/token").expanduser()))
    ap.add_argument("--runpod-config", default=str(Path("~/.runpod/config.toml").expanduser()))
    ap.add_argument("--startup-limit-min", type=float, default=15.0)
    ap.add_argument("--create-attempts", type=int, default=1)
    ap.add_argument("--create-retry-seconds", type=float, default=300.0)
    ap.add_argument("--reconcile-window-seconds", type=float, default=180.0,
                    help="after a create whose answer names no pod: how long the account is read before nothing "
                         "counts as created (SessionRunner.reconcile_create)")
    ap.add_argument("--host-draws", type=int, default=3)
    ap.add_argument("--country-code", default=None)
    ap.add_argument("--image-digest", default=None)
    ap.add_argument("--setup-timeout-s", type=float, default=3600.0)
    ap.add_argument("--poll-seconds", type=float, default=60.0)
    ap.add_argument("--poll-limit-min", type=float, default=None,
                    help="unset: derived from the priced plan's hard bound (SessionRunner: poll_lifetime)")
    ap.add_argument("--settle-seconds", type=float, default=20.0)
    ap.add_argument("--gpu-count", type=int, default=1, help="GPUs on the one pod; --max-price is the POD's price")
    ap.add_argument("--phases", default=None, help="a formal driver's phase selection (its own --phases)")
    ap.add_argument("--unit", action="append", default=None, help="a formal driver's unit selection")
    ap.add_argument("--network-volume-id", default="")
    ap.add_argument("--volume-mount-path", default="")
    ap.add_argument("--data-center-ids", default="")
    ap.add_argument("--volume-gb", type=int, default=None, help="the network volume's planned size (a formal phase)")
    ap.add_argument("--resume-from", default=None,
                    help="a driver that resumes from secured finished work: the dev box's copy, staged on the pod")
    ap.add_argument("--dry-run", action="store_true",
                    help="every $0 step (authorization, prechecks, the live provider read, the plan); no create")
    ap.add_argument("--authorization", default=None,
                    help="dry run only: the dry-run artifact `issue --dry-run` wrote outside the run directory")
    return ap


def launch_main(study: Study, launch: Launch, argv=None, *, root: Path = REPO_ROOT, description: str = "",
                gpu: str = "") -> int:
    """`h1pa_launch.main`'s shape: refuse at $0 with a reason, or run the session and close it out.

    ``--dry-run`` runs the runner's own pre-provider gates for real -- the plan at the given price,
    the live GPU quote, the account's funds and resources, every precheck (the live project
    position among them) and the relay listing -- on the dry-run artifact ``--authorization``
    names, records them in scratch (never the run directory) and stops before any create."""
    from dataclasses import replace

    from aadistill.infrastructure.session_runner import SessionRunner, run_session
    from stages.reasoning_data import h1_generation_launch as GL

    args = build_parser(description, gpu=gpu).parse_args(argv)
    try:
        #: before the artifact, the bundle or the provider is read: a closed study or kind launches nothing, a dry
        #: run included
        require_open(study, root)
        require_kind_open(study, launch.kind, root)
    except AuthorizationError as exc:
        print(f"REFUSED at $0: {exc}\nNo provider resource was created.")
        return 11
    if args.max_price is None:
        raise SystemExit("--max-price is required: read the live price first")
    if args.dry_run:
        if not args.authorization:
            raise SystemExit("--dry-run reads the dry-run artifact `issue --dry-run` wrote (--authorization)")
        args.out = args.out or str(Path(args.scr).resolve() / "dry_run_session.json")
    else:
        if args.authorization:
            raise SystemExit("--authorization names a dry-run artifact; a real launch reads the run's own")
        args.out = args.out or str(study.run_dir(args.run_id) / "runtime/session.json")
    try:
        session = session_spec(study, launch, args, root)
        if args.dry_run:
            session = replace(session, authorization_path=str(Path(args.authorization).resolve()))
        #: the artifact, its plan and its harness, read here so a missing or stale one refuses with its
        #: reason before anything else (the runner reads them again when it is built)
        auth = session.authorization_loader(Path(root) / session.authorization_path)
        auth.require_plan(session.plan_hash)
        auth.require_harness(root)
        runner = SessionRunner(session, args, root) if args.dry_run else None
    except AuthorizationError as exc:
        print(f"REFUSED at $0: {exc}\nNo provider resource was created.")
        return 11
    ok, why = GL.bundle_on_relay(args)
    print(f"{'bundle OK' if ok else 'REFUSED at $0'}: {why}")
    if not ok and not args.dry_run:
        print("No provider resource was created.")
        return 13
    if args.dry_run:
        runner.ev["bundle_on_relay"] = {"ok": ok, "why": why}
        runner.run()
        ev = runner.ev
        print(json.dumps({"terminal": ev.get("terminal"), "provider_resource_created": ev.get("provider_resource_created"),
                          "bundle_on_relay": ev["bundle_on_relay"], "budget_plan": ev.get("budget_plan"),
                          "quoted_price_per_hour": ev.get("quoted_price_per_hour"), "stock": ev.get("stock_status"),
                          "account_balance": ev.get("account_balance"), "account_resources": ev.get("account_resources"),
                          "prechecks": ev.get("prechecks"), "precheck": ev.get("precheck"),
                          "harness": runner.harness["digest"], "study_identity": session.plan_hash,
                          "record": args.out}, indent=1, default=str)[:15000])
        return 0 if ev.get("terminal") == "DRY_RUN_GATES_PASSED" and ok else 12
    rc = run_session(session, args, root)
    print(json.dumps(closeout(study, launch, args.run_id, Path(args.scr), root=root)["money"]))
    return rc


# ---- the grant, written only from the maintainer's decision ---------------------------------------------------

def ceiling_up(usd: float) -> float:
    """A ceiling written into a grant rounds UP (to 1/100 cent): rounded to the nearest cent, a W16 cap of $25.8723
    became a $25.87 ceiling, below the session it funds (2026-12-31)."""
    return math.ceil(round(float(usd) * 10000, 6)) / 10000


def write_grant(study: Study, *, decision: str, granted_by: str, root: Path = REPO_ROOT, kind: str | None = None,
                arms: tuple[str, ...] | None = None, project_cap_usd: float | None = None,
                bindings: dict | None = None) -> Path:
    """The maintainer's grant from the study's proposal (or, with ``kind``, from that kind's own proposal into its own
    grant), unchanged but for the decision: run only on the maintainer's explicit approval, which `decision` quotes.
    Binds the study identity at this commit.

    When the maintainer grants PART of a proposal: ``arms`` keeps only those arms of every kind's ``per_arm`` (and of
    ``terms``), the ceiling becoming their caps' sum and the per-session cap their largest; the proposal's
    both-arm totals move under ``proposal_totals``. ``project_cap_usd`` is the project cap the decision sets (the
    proposal's is kept as ``project_cap_before_usd``). ``bindings`` (arm -> the records that arm's sessions must bind,
    by sha256) is recorded as ``bound``; the study's issuer and launcher enforce it."""
    root = Path(root)
    from shared import budget_records as BR
    gpath, ppath = study.grant_of(kind)
    dest = BR.refuse_legacy(root / gpath, root)
    if dest.exists():
        raise AuthorizationError(f"{gpath} exists; a grant is written once")
    doc = grant_document(study, ppath, decision=decision, granted_by=granted_by, root=root, kind=kind, arms=arms,
                         project_cap_usd=project_cap_usd, bindings=bindings)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, indent=1) + "\n")
    return dest


def write_arm_grant(study: Study, *, kind: str, arm: str, proposal: Path | str, decision: str, granted_by: str,
                    root: Path = REPO_ROOT, ceiling_usd: float | None = None, project_cap_usd: float | None = None,
                    bindings: dict | None = None) -> Path:
    """A later maintainer decision funding ONE arm of a kind whose grant file already exists (`write_grant` writes a
    file once): the arm's grant, built from ``proposal`` (that arm's own) as `write_grant` builds one, goes under the
    file's ``arm_grants.<arm>``; nothing else in the file changes, so the earlier grant, its spend, its closures and
    its void remainders stay as recorded. ``ceiling_usd`` is the decision's cumulative ceiling for every attempt of
    the arm (the proposal's cap when not given); the per-session cap is the proposal's, never above that ceiling.
    The arm's envelope counts its own runs only (`arm_grant_view`, `envelope`). Refused for an arm the file closed
    (its remainder void and moved nowhere) and for an arm that already has a grant of its own."""
    root = Path(root)
    gpath, _ = study.grant_of(kind)
    dest = root / gpath
    if not dest.is_file():
        raise AuthorizationError(f"no grant at {gpath}: write the kind's grant first (write_grant)")
    base = json.loads(dest.read_text())
    if base.get("status") != "granted" or base.get("study") != study.key:
        raise AuthorizationError(f"{gpath} is not {study.key}'s granted grant")
    if arm in (base.get("arms_closed") or {}):
        raise AuthorizationError(f"{gpath} closed {arm} ({base['arms_closed'][arm].get('utc')}); its remainder is "
                                 "void and a closed arm is not granted again")
    if arm in (base.get("arm_grants") or {}):
        raise AuthorizationError(f"{gpath} :: arm_grants.{arm} exists; an arm's grant is written once")
    doc = grant_document(study, Path(proposal), decision=decision, granted_by=granted_by, root=root, kind=kind,
                         arms=(arm,), project_cap_usd=project_cap_usd, bindings=bindings)
    if ceiling_usd is not None:
        doc["ceiling_usd"] = ceiling_up(float(ceiling_usd))
        doc["per_session_hard_cap_usd"] = min(float(doc["per_session_hard_cap_usd"]), doc["ceiling_usd"])
        doc["ceiling_rule"] = ("the decision's cumulative ceiling for every attempt of this arm (each retry's cap at "
                               "most what it leaves after every earlier attempt's closeout); the per-session cap is "
                               "the proposal's derived cap")
    doc["envelope_scope"] = (f"this arm's runs only (stage_conditions.arm == {arm!r}); the file's other arms' spend, "
                             "closures and void remainders are theirs and fund nothing here")
    base.setdefault("arm_grants", {})[arm] = doc
    dest.write_text(json.dumps(base, indent=1) + "\n")
    return dest


def grant_document(study: Study, ppath: Path, *, decision: str, granted_by: str, root: Path = REPO_ROOT,
                   kind: str | None = None, arms: tuple[str, ...] | None = None, project_cap_usd: float | None = None,
                   bindings: dict | None = None) -> dict:
    """The grant `write_grant` and `write_arm_grant` write: the proposal at ``ppath``, unchanged but for the decision
    (`write_grant`'s docstring)."""
    root = Path(root)
    prop = root / ppath
    doc = json.loads(prop.read_text())
    if doc.get("status") != "proposed" or doc.get("study") != study.key:
        raise AuthorizationError(f"{ppath} is not {study.key}'s proposal")
    if not decision.strip() or not granted_by.strip():
        raise AuthorizationError("a grant quotes the maintainer's decision and names who granted it")
    app = doc.get("application")
    if isinstance(app, str) and (root / app).is_file():
        doc["application"] = {"path": app, "sha256": sha256_file(root / app)}
    #: the proposal's own "funds nothing" notes describe the proposal, not the grant
    for k in ("authorizes", "_application", "to_grant"):
        doc.pop(k, None)
    if arms:
        for k, v in (doc.get("kinds") or {}).items():
            per = v.get("per_arm") if isinstance(v, dict) else None
            if not per or set(arms) - set(per):
                raise AuthorizationError(f"{ppath} :: kinds.{k} proposes arms {sorted(per or {})}, not {sorted(arms)}")
            v["per_arm"] = {a: per[a] for a in arms}
        caps = [float(v["per_arm"][a]["per_session_hard_cap_usd"]) for v in doc["kinds"].values() for a in arms]
        doc["proposal_totals"] = {k: doc.pop(k) for k in ("ceiling_usd", "per_session_hard_cap_usd", "per_session_rule",
                                                          "expected_usd_total", "hard_caps_total_usd",
                                                          "needed_with_reserves_usd", "fits_position") if k in doc}
        doc["ceiling_usd"], doc["per_session_hard_cap_usd"] = ceiling_up(sum(caps)), max(caps)
        if isinstance(doc.get("terms"), dict) and set(arms) <= set(doc["terms"]):
            doc["terms"] = {a: doc["terms"][a] for a in arms}
        doc["arms_granted"] = list(arms)
    if project_cap_usd is not None:
        doc["project_cap_before_usd"] = doc.get("project_cumulative_cap_usd")
        doc["project_cumulative_cap_usd"] = float(project_cap_usd)
    if bindings:
        doc["bound"] = bindings
    doc.update(status="granted", granted_by=granted_by, decision=decision,
               authorizes=(f"{study.key}'s engineering validation only (scope), inside ceiling_usd cumulatively and the "
                           "project cap; one-use artifacts from `issue`; nothing formal" if not study.formal else
                           f"{study.key}'s phase only (scope): its session kinds {[kind] if kind else list(study.kinds)}, "
                           "inside ceiling_usd "
                           "cumulatively, per_session_hard_cap_usd per session and the project cap; one-use artifacts "
                           "from `issue`; no other study and no follow-up"),
               granted_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
               proposal={"path": str(ppath), "sha256": sha256_file(prop)},
               study_identity_sha256=identity_hash(study, root), granted_at_commit=git_head(root))
    return doc


def cli(study: Study, launch_spec: Callable[[], Launch], argv=None, *, gpu: str, description: str) -> int:
    """``issue | launch | closeout | position | grant`` for one study (its module's docstring)."""
    import argparse
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = ("issue", "launch", "closeout", "position", "grant")
    if not argv or argv[0] not in cmds:
        raise SystemExit(f"usage: {{{','.join(cmds)}}} ...  ({description})")
    cmd, rest = argv[0], argv[1:]
    if cmd == "launch":
        return launch_main(study, launch_spec(), rest, description=description, gpu=gpu)
    ap = argparse.ArgumentParser(prog=f"{study.key} {cmd}")
    if cmd == "issue":
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--expected-usd", type=float, required=True)
        ap.add_argument("--hard-cap-usd", type=float, required=True)
        ap.add_argument("--dry-run", action="store_true", help="read the proposal; write --out, never the run directory")
        ap.add_argument("--out", default=None)
        ap.add_argument("--note", default="")
        a = ap.parse_args(rest)
        try:
            path = issue(study, a.run_id, expected_usd=a.expected_usd, hard_cap_usd=a.hard_cap_usd,
                         dry_run=a.dry_run, out=Path(a.out) if a.out else None, note=a.note)
        except AuthorizationError as exc:
            print(f"REFUSED at $0: {exc}")
            return 11
        print(path)
        return 0
    if cmd == "closeout":
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--scr", required=True)
        a = ap.parse_args(rest)
        print(json.dumps(closeout(study, launch_spec(), a.run_id, Path(a.scr)), indent=1, default=str))
        return 0
    if cmd == "position":
        ap.add_argument("--hard-cap-usd", type=float, required=True)
        a = ap.parse_args(rest)
        out: dict = {"study": study.key}
        try:
            g = grant(study, dry_run=True)
            env = envelope(study, g)
            pos = live_position()
            out.update(grant=g["_source"], grant_status=g["status"], envelope=env, live_position=pos,
                       funding_problems=funding_problems(a.hard_cap_usd, g, env, pos))
        except AuthorizationError as exc:
            out["refused"] = str(exc)
        print(json.dumps(out, indent=1, default=str))
        return 0 if not out.get("refused") and not out.get("funding_problems") else 11
    ap.add_argument("--decision", required=True, help="the maintainer's approval, quoted")
    ap.add_argument("--granted-by", required=True)
    a = ap.parse_args(rest)
    print(write_grant(study, decision=a.decision, granted_by=a.granted_by))
    return 0
