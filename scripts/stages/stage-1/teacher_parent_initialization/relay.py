"""The round's durable copies on the private relay: put (quota-checked, re-downloaded and re-hashed), get (re-hashed),
the permanent removal of a superseded save point, and the listing of the records' own copies (`records`: what a
replacement attempt restores from when the lost pod's evidence never reached the dev box). Every call is online and runs in its own process when the
caller's process has ``HF_HUB_OFFLINE=1`` set (huggingface_hub reads it at import): `run_online`.

A record is ``{"relay", "prefix", "files_sha256": {rel: sha}, "bytes": {rel: n}, "verified", ...}``; `get` refuses a
file whose bytes are not the record's. Nothing here names a unit or a run: the caller passes the prefix.

An upload that did not verify (a timeout, a lost answer, a process that ended) leaves its object UNCERTAIN: nothing,
part of it, or all of it may be on the relay. Two read-mostly operations settle it without guessing (maintainer review
2026-12-15, P1-1): `probe` reads what the relay holds at the object's prefix against the bytes the upload meant to
write (``absent`` / ``partial`` / ``complete`` / ``foreign``), and `verify` downloads a complete object again and
re-hashes it -- the same bytes are then the record's, never sent twice. `remove` with ``whole_prefix`` deletes
everything under the object's own prefix and every LFS object of its intended bytes, including ones no path names.
A `put` with ``no_overwrite`` never writes over other bytes at its prefix: it refuses, and the caller cleans first.

A PUBLISHED object -- one whose record (`POINTER`) is beside its files, so a takeover's listing finds it -- is never
taken for an uncertain one (maintainer review of 08e8f625, P1-A): `probe` reads the pointer and says whose bytes it
names; `verify` tells a definite mismatch (every file downloaded, a hash differs) from a download that failed (a
timeout, an error: nothing is known); `remove` refuses a prefix whose pointer names other bytes than the record it was
asked to remove; `put` never writes a pointer over a pointer of other bytes, and with ``no_overwrite`` never writes
files beside one.

A long `put` or `verify` is WATCHED when its payload carries ``watch`` (`run_online`, `_run_watched`): the child runs
in its own process group and downloads into a transfer directory of its own (never the trainer's output directory),
and writes its progress there (`Progress`: its phase, the files it uploaded, every file it downloaded and re-hashed,
and how far the current hash has got). A child whose downloads and hashes stop moving for ``stall_seconds`` is a
STALLED client, not a slow one (`logs/experiences/stage-1/pods/a-slow-host-starves-the-shared-relay-lock.md`: a
verifying download that read nothing for 84 minutes was waited out to its 3.06 h bound): it is killed with everything
it started, its directory removed, and the answer says
so (``watch.stalled``, with what it had uploaded and re-hashed), so the caller can verify again without uploading.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

POD_TOKEN = Path("/workspace/hf/token")
ROOT_PREFIX = "durable/stage1_teacher_parent_init"
#: a durable record's own copy beside its files (``<record prefix>/record.json``): how a later attempt finds a save
#: point or a final when the pod that wrote it was lost before the dev box pulled its evidence
POINTER = "record.json"


class RelayError(RuntimeError):
    pass


def sha256_file(p: Path, beat=None) -> str:
    """The file's sha256, read in 16 MiB chunks; ``beat(bytes_hashed)`` (optional) after each chunk."""
    h = hashlib.sha256()
    n = 0
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
            n += len(chunk)
            if beat is not None:
                beat(n)
    return h.hexdigest()


#: a watched child's progress file in its transfer directory (`Progress`, read by `_run_watched`)
PROGRESS = "progress.json"


class Progress:
    """What a watched child (`run_online` with ``watch``) tells its parent, in ``<work>/progress.json``: ``phase``
    (``start``: listing and quota; ``upload``; ``verify``: the verifying download and re-hash), ``uploaded`` (the
    files sent), ``hashed`` (rel -> sha256 of every file downloaded and re-hashed so far), and while a file is being
    re-hashed its name and ``hashed_bytes``. Written whole (a rename) at every phase and file, and at most once per
    ``every_s`` while a large file hashes -- the parent's evidence that a slow hash is alive. Without a work directory
    (an unwatched call) nothing is written."""

    def __init__(self, work: Path | None, every_s: float = 1.0):
        self.path = None if work is None else Path(work) / PROGRESS
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every_s, self.last = float(every_s), 0.0
        self.doc: dict = {"phase": "start", "uploaded": [], "hashed": {}}

    def _write(self) -> None:
        if self.path is None:
            return
        tmp = self.path.with_name(f".{PROGRESS}.partial")
        tmp.write_text(json.dumps({**self.doc, "epoch": time.time()}))
        os.replace(tmp, self.path)
        self.last = time.time()

    def set(self, **kw) -> None:
        self.doc.update(kw)
        self._write()

    def hashing(self, name: str, n: int) -> None:
        self.doc.update(file=name, hashed_bytes=int(n))
        if time.time() - self.last >= self.every_s:
            self._write()

    def hashed(self, name: str, sha: str) -> None:
        self.doc["hashed"] = {**self.doc["hashed"], name: sha}
        self.doc.update(file=None, hashed_bytes=0)
        self._write()


def git_blob_sha1(p: Path) -> str:
    """The git blob id of a file: what the hub reports for a file it does not keep in LFS (a small JSON)."""
    h = hashlib.sha1()
    h.update(b"blob %d\0" % Path(p).stat().st_size)
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _token(token_file: Path | None = None) -> str | None:
    for p in (token_file, POD_TOKEN, Path("~/.cache/huggingface/token").expanduser()):
        if p is not None and Path(p).is_file():
            return Path(p).read_text().strip()
    return None


def _repo(relay: str | None) -> str:
    if relay:
        return relay
    from shared.deployment import MAIN_RELAY
    return MAIN_RELAY


def _same(info, want_sha256: str, local: Path | None) -> bool:
    """Whether the relay's file ``info`` holds the intended bytes: an LFS file by its sha256, a small (non-LFS) file by
    its git blob id against the local file's."""
    lfs = getattr(info, "lfs", None)
    if lfs is not None:
        return lfs.sha256 == want_sha256
    return local is not None and getattr(info, "blob_id", None) == git_blob_sha1(local)


def _weights(files: dict | None) -> dict:
    """A record's files without its own pointer: what the record's identity is."""
    return {k: v for k, v in (files or {}).items() if k != POINTER}


def _read_pointer(repo: str, prefix: str, token: str | None) -> dict:
    """The record published at ``prefix`` (its `POINTER`), downloaded fresh; raises when it cannot be read."""
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory() as tmp:
        return json.loads(Path(hf_hub_download(repo, f"{prefix}/{POINTER}", repo_type="model", token=token,
                                               cache_dir=f"{tmp}/hf", force_download=True)).read_text())


def published(rec: dict | None) -> dict | None:
    """What a published record says about itself (for a caller's record: never its whole history)."""
    if not rec:
        return None
    return {k: rec.get(k) for k in ("relay", "prefix", "tag", "step", "attempt", "verified", "files_sha256", "bytes",
                                    "utc", "intent_utc")}


def _download_hashes(repo: str, prefix: str, names, token: str | None, scratch: Path | None,
                     work: Path | None = None, prog: Progress | None = None) -> dict[str, str]:
    """Every file of ``names`` downloaded into a fresh cache and re-hashed (rel -> sha256). ``work`` (a watched
    child's transfer directory): the downloads land in ``<work>/data`` -- the only place its parent measures -- and
    ``prog`` reports each file and the hash's progress; otherwise a temporary directory under ``scratch``."""
    from huggingface_hub import hf_hub_download
    got = {}
    if work is not None:
        (Path(work) / "data").mkdir(parents=True, exist_ok=True)
        where = contextlib.nullcontext(str(Path(work) / "data"))
    else:
        where = tempfile.TemporaryDirectory(dir=str(scratch) if scratch else None)
    with where as tmp:
        for k in sorted(names):
            if prog is not None:
                prog.set(file=k, hashed_bytes=0)
            p = Path(hf_hub_download(repo, f"{prefix}/{k}", repo_type="model", token=token, cache_dir=f"{tmp}/hf",
                                     force_download=True))
            got[k] = sha256_file(p) if prog is None else sha256_file(p, beat=lambda n, k=k: prog.hashing(k, n))
            if prog is not None:
                prog.hashed(k, got[k])
            shutil.rmtree(f"{tmp}/hf", ignore_errors=True)
    return got


def put(files: dict[str, Path], prefix: str, *, message: str, relay: str | None = None,
        token_file: Path | None = None, scratch: Path | None = None, expected: dict[str, str] | None = None,
        no_overwrite: bool = False, work: Path | None = None) -> dict:
    """Upload ``files`` (relative name -> local path) under ``prefix``, then download each again into a fresh cache and
    re-hash it. Refused (never raised) when the relay's quota does not admit the bytes: ``verified`` is False.

    A file already at its path with the intended bytes is not sent again (a retry of an upload whose answer was lost
    sends nothing and only verifies). ``expected`` (rel -> sha256, hashed by the caller before the upload, the record's
    identity) replaces hashing here; the verifying download is compared with it. ``no_overwrite``: other bytes at a
    path of this prefix are refused (``foreign``), never written over -- an overwritten LFS object stays in the
    relay's history and holds quota no record counts -- and so is a prefix whose published record (`POINTER`) names
    other files (``published`` says whose). A pointer is never written over a pointer that names other files, with or
    without the flag: one prefix publishes one object. ``work``: a watched child's transfer directory (`Progress`;
    the verifying download lands there)."""
    from huggingface_hub import HfApi
    from aadistill.runtime.hub_capacity import would_accept
    prog = Progress(work)                          #: writes nothing without a work directory (an unwatched call)
    prog.set(phase="start")
    if not files:
        #: an empty list re-downloads nothing and so would compare equal: it never shows anything was saved
        return {"relay": _repo(relay), "prefix": prefix, "files_sha256": {}, "bytes": {}, "verified": False,
                "refused": "no files to upload: an empty list proves nothing was saved"}
    repo, token = _repo(relay), _token(token_file)
    if expected is not None and set(expected) != set(files):
        raise RelayError(f"{prefix}: the expected hashes name {sorted(expected)}, the files {sorted(files)}")
    want = dict(expected) if expected is not None else {k: sha256_file(Path(p)) for k, p in files.items()}
    sizes = {k: Path(p).stat().st_size for k, p in files.items()}
    out = {"relay": repo, "prefix": prefix, "files_sha256": want, "bytes": sizes}
    api = HfApi(token=token)
    ask = [f"{prefix}/{k}" for k in files] + ([f"{prefix}/{POINTER}"] if POINTER not in files else [])
    there = {i.path: i for i in api.get_paths_info(repo, ask, repo_type="model")}
    ptr_path = f"{prefix}/{POINTER}"
    if ptr_path in there:
        #: the prefix already publishes a record: whose files does it name?
        theirs = _weights(_read_pointer(repo, prefix, token).get("files_sha256"))
        mine = (_weights(json.loads(Path(files[POINTER]).read_text()).get("files_sha256")) if POINTER in files
                else _weights(want))
        if theirs != mine and (POINTER in files or no_overwrite):
            return {**out, "verified": False, "uploaded": [], "foreign": [POINTER],
                    "published": {"files_sha256": theirs},
                    "refused": f"{prefix} publishes a record of other files: never written over, never written beside"}
    foreign = [k for k in sorted(files) if f"{prefix}/{k}" in there
               and not _same(there[f"{prefix}/{k}"], want[k], Path(files[k]))]
    if POINTER in files:
        foreign = [k for k in foreign if k != POINTER]       #: the same record's pointer, rewritten: not foreign
    todo = [k for k in sorted(files) if f"{prefix}/{k}" not in there or k in foreign
            or (k == POINTER and not _same(there[f"{prefix}/{k}"], want[k], Path(files[k])))]
    out["present"] = sorted(set(files) - set(todo))
    if foreign:
        out["foreign"] = foreign
        if no_overwrite:
            return {**out, "verified": False, "uploaded": [],
                    "refused": f"other bytes at {foreign} under this prefix: cleaned first, never written over"}
    if todo:
        verdict = would_accept(repo, [sizes[k] for k in todo], token)
        out["quota"] = str(verdict)
        if not verdict.accepted:
            return {**out, "verified": False, "refused": "the relay's storage quota does not admit the bytes"}
    t0 = time.time()
    if todo:
        prog.set(phase="upload")
    for k in todo:
        api.upload_file(path_or_fileobj=str(files[k]), path_in_repo=f"{prefix}/{k}", repo_id=repo,
                        repo_type="model", commit_message=f"{message}: {k}")
        prog.set(uploaded=[*prog.doc["uploaded"], k])
    out["uploaded"], out["upload_seconds"] = todo, round(time.time() - t0, 1)
    t1 = time.time()
    #: every file the record names is on the relay now (sent here, or there already with its bytes): what follows is
    #: read-only -- a retry of it never uploads (`train_driver.secure_copy`)
    prog.set(phase="verify", upload_complete=True)
    got = _download_hashes(repo, prefix, files, token, scratch, work=work, prog=prog if work is not None else None)
    return {**out, "downloaded_sha256": got, "verified": got == want, "verify_seconds": round(time.time() - t1, 1),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule": "uploaded, downloaded again into a fresh cache and re-hashed"}


def probe(prefix: str, expected: dict[str, str] | None, sizes: dict[str, int] | None = None, *,
          relay: str | None = None, token_file: Path | None = None) -> dict:
    """What the relay holds at ``prefix`` against the bytes an upload meant to write there (``expected``: rel ->
    sha256; ``sizes``: rel -> bytes), read-only. ``state``:

    * ``absent``   -- no path under the prefix and no LFS object of an intended sha256 anywhere in the repository;
    * ``complete`` -- every intended file at its path with the intended bytes -- an LFS file by the sha256 the server
      keeps for it (no weights downloaded), a small file by the sha256 of its content, downloaded -- and nothing else
      under the prefix but the record's pointer;
    * ``partial``  -- some of it (a path, or an LFS object no path names yet), none of it other bytes;
    * ``foreign``  -- other bytes at an intended path, or files the upload never meant to write.

    ``pointer_record``: the record PUBLISHED at the prefix (its `POINTER`, read), or None; ``pointer_names_these_bytes``:
    whether it names exactly the intended files. A published object is a durable copy a takeover restores from: a
    caller never takes it for an uncertain one. ``held_bytes``: what the prefix and the intended LFS objects occupy
    (each object once). ``readable`` is True only when every read succeeded (the pointer's included); an exception is
    the caller's ``unreadable``."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    repo, token = _repo(relay), _token(token_file)
    api = HfApi(token=token)
    try:
        listed = [i for i in api.list_repo_tree(repo, path_in_repo=prefix, recursive=True, repo_type="model")
                  if hasattr(i, "size") and not hasattr(i, "tree_id")]
    except EntryNotFoundError:
        listed = []
    paths = {i.path: i for i in listed}
    exp = _weights(expected)
    stored = {o.file_oid: int(o.size) for o in api.list_lfs_files(repo) if o.file_oid in set(exp.values())}
    files = {}
    small = [k for k in exp if f"{prefix}/{k}" in paths and getattr(paths[f"{prefix}/{k}"], "lfs", None) is None]
    #: a small (non-LFS) file has no server-side sha256: its CONTENT is read and hashed (a few hundred bytes each:
    #: resume identity, configs, completion records). Equal sizes never stand for equal content (review of a77acf57)
    content = _download_hashes(repo, prefix, small, token, None) if small else {}
    for k, sha in sorted(exp.items()):
        i = paths.get(f"{prefix}/{k}")
        if i is None:
            files[k] = {"present": False}
            continue
        lfs = getattr(i, "lfs", None)
        same = (lfs.sha256 == sha) if lfs is not None else content.get(k) == sha
        files[k] = {"present": True, "size": int(i.size), "lfs_sha256": getattr(lfs, "sha256", None),
                    "checked_by": "the server's LFS sha256" if lfs is not None else "its content, downloaded and hashed",
                    "matches": same}
    extra = sorted(p for p in paths if p.removeprefix(prefix + "/") not in exp and p != f"{prefix}/{POINTER}")
    pointer = f"{prefix}/{POINTER}" in paths
    ptr = _read_pointer(repo, prefix, token) if pointer else None
    if any(v["present"] and not v["matches"] for v in files.values()) or extra:
        state = "foreign"
    elif exp and all(v["present"] for v in files.values()):
        state = "complete"
    elif not paths and not stored:
        state = "absent"
    else:
        state = "partial"
    named = {getattr(getattr(i, "lfs", None), "sha256", None) for i in listed}
    held = sum(int(i.size) for i in listed) + sum(n for o, n in stored.items() if o not in named)
    return {"relay": repo, "prefix": prefix, "state": state, "files": files, "extra_paths": extra, "pointer": pointer,
            "pointer_record": published(ptr),
            "pointer_names_these_bytes": bool(ptr) and bool(exp) and _weights(ptr.get("files_sha256")) == exp,
            "stored_lfs_objects": stored, "held_bytes": held, "readable": True,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def verify(record: dict, *, scratch: Path | None = None, token_file: Path | None = None, work: Path | None = None,
           only=None) -> dict:
    """Every file of ``record`` downloaded again into a fresh cache and re-hashed against ``files_sha256``: an upload
    whose answer was lost becomes the record's verified copy without sending a byte again. ``outcome``: ``match``;
    ``mismatch`` -- every file downloaded and one hashes otherwise (the relay holds other bytes: a fact); ``error`` --
    a download did not finish (a timeout, the network, permissions, the service, the scratch disk): NOTHING is known
    about the bytes, and nothing may be decided from it. ``only``: these files of the record (the rest were downloaded
    and re-hashed by an earlier try of the same copy, `train_driver.secure_copy`); the answer is about them alone.
    ``work``: a watched child's transfer directory (`Progress`)."""
    t0 = time.time()
    want = _weights(record["files_sha256"])
    if only is not None:
        unknown = sorted(set(only) - set(want))
        if unknown:
            raise RelayError(f"{record['prefix']}: {unknown} are not files of the record")
        want = {k: want[k] for k in only}
    base = {"utc": None, "rule": "downloaded again into a fresh cache and re-hashed (no upload)",
            **({"only": sorted(want)} if only is not None else {})}
    prog = Progress(work)
    prog.set(phase="verify", upload_complete=True)
    try:
        got = _download_hashes(record["relay"], record["prefix"], want, _token(token_file), scratch, work=work,
                               prog=prog if work is not None else None)
    except Exception as exc:  # noqa: BLE001 -- unknown, never a verdict on the bytes
        return {**base, "verified": False, "outcome": "error", "error": f"{type(exc).__name__}: {str(exc)[:800]}",
                "verify_seconds": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return {**base, "downloaded_sha256": got, "verified": got == want, "outcome": "match" if got == want else "mismatch",
            "mismatched": sorted(k for k in want if got.get(k) != want[k]),
            "verify_seconds": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def get(record: dict, dest: Path, *, only: tuple[str, ...] | None = None, token_file: Path | None = None) -> dict:
    """Every file of ``record`` (or ``only`` those) into ``dest/<rel>``, atomically, each re-hashed against it."""
    from huggingface_hub import hf_hub_download
    repo, base, token = record["relay"], record["prefix"], _token(token_file)
    if not record.get("verified"):
        raise RelayError(f"{base}: the record was never verified")
    done = {}
    for k, want in sorted(record["files_sha256"].items()):
        if only is not None and k not in only:
            continue
        target = Path(dest) / k
        if target.is_file() and sha256_file(target) == want:
            done[k] = "present"
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        cache = Path(dest) / ".hf_relay"
        src = Path(hf_hub_download(repo, f"{base}/{k}", repo_type="model", token=token, cache_dir=str(cache)))
        tmp = target.with_name(f".{target.name}.partial")
        #: the cache sits under dest and is removed below, so its blob is moved, not copied: one copy of a 2.2 GiB
        #: final on the disk at a time, not two (the dev box's free space, 2026-11-18)
        shutil.move(os.path.realpath(src), tmp)
        got = sha256_file(tmp)
        if got != want:
            tmp.unlink(missing_ok=True)
            raise RelayError(f"{k} from {repo}:{base} hashes to {got[:12]}, the record says {want[:12]}")
        os.replace(tmp, target)
        shutil.rmtree(cache, ignore_errors=True)
        done[k] = "downloaded"
    return {"from": f"{repo}:{base}", "files": done, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def remove(record: dict, *, message: str, token_file: Path | None = None, whole_prefix: bool = False) -> dict:
    """Delete a superseded record's paths -- its own pointer (`POINTER`) with them, whether or not the record names it --
    and permanently delete their LFS objects (only permanent deletion frees the quota), then read the listing back.
    Used for a unit's PREVIOUS save point after the next one verified, and for a final's redundant relay copy.

    ``whole_prefix`` (an uncertain object's cleanup): every file under the record's own prefix as well, and every LFS
    object of those files and of the record's intended sha256s, whether or not a path names it (an upload that ended
    between its LFS transfer and its commit). The prefix is one object's (``.../savepoints/<tag>``,
    ``.../final/<sha>``); a caller never passes a prefix that holds other objects.

    REFUSED (nothing deleted, ``refused``, ``published``) when the prefix publishes a record (`POINTER`) that names
    other files than ``record`` does -- another attempt's durable copy, or one whose identity the caller does not
    hold -- whatever the caller believes. An LFS object a path that stays still references is never deleted."""
    from huggingface_hub import CommitOperationDelete, HfApi
    from huggingface_hub.errors import EntryNotFoundError
    repo, base, token = record["relay"], record["prefix"], _token(token_file)
    api = HfApi(token=token)
    paths = [f"{base}/{k}" for k in sorted(set(record.get("files_sha256") or {}) | {POINTER})]
    infos = list(api.get_paths_info(repo, paths, repo_type="model"))
    if any(i.path == f"{base}/{POINTER}" for i in infos):
        theirs = _read_pointer(repo, base, token)
        if _weights(theirs.get("files_sha256")) != _weights(record.get("files_sha256")):
            return {"removed_paths": [], "lfs_objects_deleted": 0, "lfs_left": [], "shared_oids_kept": [],
                    "freed_bytes": 0, "paths_left": [f"{base}/{POINTER}"], "verified_absent": False,
                    "published": published(theirs),
                    "refused": f"{base} publishes a record of other files than the one asked to be removed: "
                               "protected, nothing deleted",
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if whole_prefix:
        try:
            infos += [i for i in api.list_repo_tree(repo, path_in_repo=base, recursive=True, repo_type="model")
                      if hasattr(i, "size") and not hasattr(i, "tree_id") and i.path not in paths]
        except EntryNotFoundError:
            pass
        paths = sorted(set(paths) | {i.path for i in infos})
    there = sorted({i.path for i in infos})
    if there:
        api.create_commit(repo, operations=[CommitOperationDelete(path_in_repo=p) for p in there],
                          commit_message=message, repo_type="model")
    oids = set((record.get("files_sha256") or {}).values())
    if whole_prefix:
        oids |= {i.lfs.sha256 for i in infos if getattr(i, "lfs", None) is not None}
    #: one LFS object serves every path with its sha256: an object a path that STAYS still references is not
    #: permanently deleted (that would empty the kept path); it frees nothing and is reported as shared
    kept = {getattr(getattr(i, "lfs", None), "sha256", None)
            for i in api.list_repo_tree(repo, recursive=True, repo_type="model") if hasattr(i, "size")}
    shared = sorted(oids & kept)
    objs = [o for o in api.list_lfs_files(repo) if o.file_oid in oids - kept]
    if objs:
        api.permanently_delete_lfs_files(repo, objs, rewrite_history=True)
    left = [o.file_oid for o in api.list_lfs_files(repo) if o.file_oid in oids - kept]
    still = [i.path for i in api.get_paths_info(repo, paths, repo_type="model")]
    return {"removed_paths": there, "lfs_objects_deleted": len(objs), "lfs_left": left, "shared_oids_kept": shared,
            "freed_bytes": sum(int(o.size) for o in objs if o.file_oid not in left), "paths_left": still,
            "verified_absent": not left and not still, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def records(prefix: str, *, relay: str | None = None, token_file: Path | None = None) -> dict:
    """Every pointer (`POINTER`) under ``prefix``: the record it holds, and whether each file it names is on the relay
    (``present``) -- the listing a replacement attempt restores from."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    repo, token = _repo(relay), _token(token_file)
    api = HfApi(token=token)
    try:
        paths = {i.path for i in api.list_repo_tree(repo, path_in_repo=prefix, recursive=True, repo_type="model")
                 if not hasattr(i, "tree_id")}
    except EntryNotFoundError:
        paths = set()
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for p in sorted(x for x in paths if x.rsplit("/", 1)[-1] == POINTER):
            rec = json.loads(Path(hf_hub_download(repo, p, repo_type="model", token=token, cache_dir=f"{tmp}/hf",
                                                  force_download=True)).read_text())
            missing = [k for k in rec.get("files_sha256", {}) if f"{rec.get('prefix')}/{k}" not in paths]
            out.append({"pointer": p, "record": rec, "present": bool(rec.get("files_sha256")) and not missing,
                        "missing": missing})
    return {"relay": repo, "prefix": prefix, "records": out, "verified": True,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


#: the child's parent, so the child ends with it (`_die_with_parent`): an upload never outlives the process that
#: recorded its intent, so a later reading of the relay is never raced by an orphaned uploader
PARENT_ENV = "AADISTILL_RELAY_PARENT_PID"


def _die_with_parent() -> None:
    """Linux: SIGKILL this child when the thread that started it ends; if the parent is already gone, end now."""
    want = os.environ.get(PARENT_ENV)
    if not want or not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))     #: PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 -- without it the parent's timeout still kills the child
        return
    if str(os.getppid()) != want:
        os._exit(9)


def run_online(op: str, payload: dict, timeout_s: float = 3600) -> dict:
    """`put` / `get` / `remove` / `probe` / `verify` / `records` in a child process with the hub online; one JSON line
    back. Never raises: a failure is ``{"verified": False, "error": ...}``. The child is killed at ``timeout_s`` and
    when this process ends (`_die_with_parent`). A `put` or `verify` whose payload carries ``watch`` is watched for a
    stall (`_run_watched`)."""
    if payload.get("watch") and op in ("put", "verify"):
        return _run_watched(op, payload, timeout_s)
    try:
        res = subprocess.run([sys.executable, str(Path(__file__).resolve()), op, json.dumps(payload)],
                             env={**os.environ, "HF_HUB_OFFLINE": "0", PARENT_ENV: str(os.getpid())},
                             capture_output=True, text=True, timeout=timeout_s)
        lines = [x for x in (res.stdout or "").splitlines() if x.startswith("{")]
        return json.loads(lines[-1]) if lines else {"verified": False, "error": (res.stderr or "")[-2000:]}
    except Exception as exc:  # noqa: BLE001
        return {"verified": False, "error": f"{type(exc).__name__}: {str(exc)[:1000]}"}


#: a watched child's transfer directory under the watch's ``root``: ``<op>-<parent pid>-<ns>`` (`_sweep_transfers`)
TRANSFER_PREFIXES = ("put-", "verify-")


def _alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, OverflowError):
        return True
    return True


def _sweep_transfers(root: Path) -> list[str]:
    """Transfer directories under ``root`` whose parent process is gone (a driver killed mid-transfer: its child died
    with it, `_die_with_parent`, and left its downloads): removed, so no attempt's bytes outlive it on the disk."""
    gone = []
    for p in sorted(Path(root).iterdir()) if Path(root).is_dir() else []:
        parts = p.name.split("-")
        if p.is_dir() and p.name.startswith(TRANSFER_PREFIXES) and len(parts) == 3 and parts[1].isdigit() \
                and not _alive(int(parts[1])):
            shutil.rmtree(p, ignore_errors=True)
            gone.append(p.name)
    return gone


def _signature(work: Path) -> tuple:
    """What a watched child has effectively done, as its parent can see it: the files under ``<work>/data`` (their
    count, apparent and ALLOCATED bytes, and the latest modification -- a xet download sets the file's full size
    first and fills it chunk by chunk, so only the allocated bytes and the modification time move), and the child's
    own progress (`Progress`: its phase, the files uploaded and re-hashed, the bytes of the hash in progress). Log
    lines are not progress: stdout and stderr live beside ``data``, never in it."""
    n = size = alloc = latest = 0
    for dirpath, _dirs, names in os.walk(Path(work) / "data"):
        for name in names:
            try:
                st = os.stat(os.path.join(dirpath, name))
            except OSError:
                continue
            n, size, alloc = n + 1, size + st.st_size, alloc + getattr(st, "st_blocks", 0) * 512
            latest = max(latest, st.st_mtime_ns)
    prog = _read_progress(work)
    return (n, size, alloc, latest, prog.get("phase"), len(prog.get("uploaded") or []), len(prog.get("hashed") or {}),
            prog.get("file"), prog.get("hashed_bytes"))


def _read_progress(work: Path) -> dict:
    try:
        return json.loads((Path(work) / PROGRESS).read_text())
    except (OSError, ValueError):
        return {}


def _kill_group(proc) -> None:
    """The child and everything it started (its own process group, `start_new_session`), killed and reaped. Only a
    group the child itself leads is signalled (its pgid is its pid); otherwise the child alone."""
    try:
        leads = int(proc.pid) > 1 and os.getpgid(proc.pid) == int(proc.pid)
    except (ProcessLookupError, PermissionError, OSError, TypeError, ValueError):
        leads = False
    for kill in ((lambda: os.killpg(proc.pid, signal.SIGKILL)) if leads else None, proc.kill):
        if kill is None:
            continue
        try:
            kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.wait(timeout=60)
    except Exception:  # noqa: BLE001 -- a child that cannot be reaped is reported by the caller's answer
        pass


def _run_watched(op: str, payload: dict, timeout_s: float, *, popen=subprocess.Popen, clock=time.monotonic,
                 sleep=time.sleep) -> dict:
    """`run_online` for a long `put` / `verify` (``payload["watch"]``: ``root``, ``stall_seconds``, ``poll_seconds``,
    and an optional ``heartbeat`` ``{"path", "token"}`` rewritten every poll while the child lives -- the lease of the
    record whose copy this is, `train_driver.lease_open`).

    The child runs in a process group of its own, in a transfer directory of its own under ``root`` (``data`` for its
    downloads, `PROGRESS`, its stdout and stderr). Every ``poll_seconds`` the parent reads what the child effectively
    did (`_signature`); a change resets the stall clock. While the child UPLOADS the clock does not run: what it sends
    is not visible here, and the upload keeps the whole-transfer bound only. A child whose signature has not changed
    for ``stall_seconds`` in any other phase (listing, the verifying download, the re-hash) is STALLED; one still
    running at ``timeout_s`` has TIMED OUT. Either way it is killed with everything it started (`_kill_group`). The
    transfer directory is removed whatever happened (a SIGKILLed child's temporary files never stay), and directories
    left by a parent that died are swept first (`_sweep_transfers`).

    Returns the child's answer, or ``{"verified": False, "outcome": "error", "error": ...}`` for a killed child, with
    ``watch`` (``stalled``, ``timed_out``, ``phase``, ``seconds``, ``uploaded``, ``hashed`` -- every file the child
    downloaded and re-hashed, with its sha256) and, when every upload had finished before it ended,
    ``upload_complete``. Never raises."""
    w = payload["watch"]
    stall_s, poll_s = float(w["stall_seconds"]), max(0.01, float(w["poll_seconds"]))
    root = Path(w["root"])
    work = None
    t0 = clock()
    info = {"stalled": False, "timed_out": False, "stall_seconds": stall_s, "poll_seconds": poll_s}
    try:
        root.mkdir(parents=True, exist_ok=True)
        info["swept"] = _sweep_transfers(root)
        work = root / f"{op}-{os.getpid()}-{time.time_ns()}"
        (work / "data").mkdir(parents=True)
        child = {k: v for k, v in payload.items() if k != "watch"}
        child["work"] = str(work)
        hb = w.get("heartbeat") or None
        with open(work / "stdout", "w") as out, open(work / "stderr", "w") as err:
            proc = popen([sys.executable, str(Path(__file__).resolve()), op, json.dumps(child)],
                         env={**os.environ, "HF_HUB_OFFLINE": "0", PARENT_ENV: str(os.getpid())},
                         stdout=out, stderr=err, start_new_session=True)
            last, moved = None, clock()
            while proc.poll() is None:
                now = clock()
                sig = _signature(work)
                if sig != last:
                    last, moved = sig, now
                if sig[4] == "upload":
                    moved = now                          #: the stall clock does not run while bytes go out unseen
                if hb:
                    _beat(hb)
                if now - t0 >= float(timeout_s):
                    info["timed_out"] = True
                    break
                if now - moved >= stall_s:
                    info["stalled"] = True
                    break
                sleep(min(poll_s, max(0.01, float(timeout_s) - (now - t0))))
            if proc.poll() is None:
                _kill_group(proc)
        prog = _read_progress(work)
        info.update(phase=prog.get("phase"), uploaded=prog.get("uploaded") or [], hashed=prog.get("hashed") or {},
                    seconds=round(clock() - t0, 1), returncode=proc.returncode)
        if info["stalled"] or info["timed_out"]:
            why = (f"stalled: nothing downloaded, re-hashed or listed for {stall_s:.0f} s in its {prog.get('phase')} "
                   "phase (killed with everything it started)" if info["stalled"] else
                   f"TimeoutExpired: still running at its {float(timeout_s):.0f} s bound (killed)")
            res = {"verified": False, "outcome": "error", "error": why}
        else:
            lines = [x for x in (work / "stdout").read_text().splitlines() if x.startswith("{")]
            res = json.loads(lines[-1]) if lines else {"verified": False,
                                                       "error": (work / "stderr").read_text()[-2000:]}
        if prog.get("upload_complete"):
            res["upload_complete"] = True
        res["watch"] = info
        return res
    except Exception as exc:  # noqa: BLE001
        return {"verified": False, "outcome": "error", "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                "watch": info}
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


def _beat(hb: dict) -> None:
    """The holder's heartbeat (``hb``: ``path``, ``token``), rewritten whole."""
    p = Path(hb["path"])
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.partial")
        tmp.write_text(json.dumps({"token": hb.get("token"), "epoch": time.time(), "pid": os.getpid(),
                                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        os.replace(tmp, p)
    except OSError:
        pass                                             #: a missed beat ages the lease; the transfer goes on


def dispatch(op: str, payload: dict) -> dict:
    """One operation from its JSON payload, as `run_online`'s child runs it: an exception is ``{"verified": False,
    "error": ...}``, never raised. A test calls it in its own process with the hub's API replaced."""
    try:
        work = Path(payload["work"]) if payload.get("work") else None
        if op == "put":
            out = put({k: Path(v) for k, v in payload["files"].items()}, payload["prefix"],
                      message=payload["message"], scratch=Path(payload["scratch"]) if payload.get("scratch") else None,
                      expected=payload.get("expected"), no_overwrite=bool(payload.get("no_overwrite")), work=work)
        elif op == "probe":
            out = probe(payload["prefix"], payload.get("expected"), payload.get("sizes"), relay=payload.get("relay"))
            out["verified"] = True                       #: the reading succeeded (its result is ``state``)
        elif op == "verify":
            out = verify(payload["record"], scratch=Path(payload["scratch"]) if payload.get("scratch") else None,
                         work=work, only=payload.get("only"))
        elif op == "get":
            out = {**get(payload["record"], Path(payload["dest"]), only=tuple(payload["only"]) if payload.get("only")
                         else None), "verified": True}
        elif op == "remove":
            out = remove(payload["record"], message=payload["message"], whole_prefix=bool(payload.get("whole_prefix")))
            out["verified"] = out["verified_absent"]
        elif op == "records":
            out = records(payload["prefix"])
        else:
            raise RelayError(f"unknown op {op!r}")
    except Exception as exc:  # noqa: BLE001
        out = {"verified": False, "error": f"{type(exc).__name__}: {str(exc)[:1500]}"}
    return out


def _main(argv: list[str]) -> int:
    repo_root = Path(__file__).resolve().parents[4]
    for p in ("src", "scripts", "scripts/stages/stage-1"):
        if str(repo_root / p) not in sys.path:
            sys.path.insert(0, str(repo_root / p))
    _die_with_parent()
    out = dispatch(argv[0], json.loads(argv[1]))
    print(json.dumps(out, default=str))
    return 0 if out.get("verified") else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
