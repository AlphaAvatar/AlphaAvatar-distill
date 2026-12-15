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
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

POD_TOKEN = Path("/workspace/hf/token")
ROOT_PREFIX = "durable/stage1_teacher_parent_init"


class RelayError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _download_hashes(repo: str, prefix: str, names, token: str | None, scratch: Path | None) -> dict[str, str]:
    from huggingface_hub import hf_hub_download
    got = {}
    with tempfile.TemporaryDirectory(dir=str(scratch) if scratch else None) as tmp:
        for k in sorted(names):
            got[k] = sha256_file(Path(hf_hub_download(repo, f"{prefix}/{k}", repo_type="model", token=token,
                                                      cache_dir=f"{tmp}/hf", force_download=True)))
            shutil.rmtree(f"{tmp}/hf", ignore_errors=True)
    return got


def put(files: dict[str, Path], prefix: str, *, message: str, relay: str | None = None,
        token_file: Path | None = None, scratch: Path | None = None, expected: dict[str, str] | None = None,
        no_overwrite: bool = False) -> dict:
    """Upload ``files`` (relative name -> local path) under ``prefix``, then download each again into a fresh cache and
    re-hash it. Refused (never raised) when the relay's quota does not admit the bytes: ``verified`` is False.

    A file already at its path with the intended bytes is not sent again (a retry of an upload whose answer was lost
    sends nothing and only verifies). ``expected`` (rel -> sha256, hashed by the caller before the upload, the record's
    identity) replaces hashing here; the verifying download is compared with it. ``no_overwrite``: other bytes at a
    path of this prefix are refused (``foreign``), never written over -- an overwritten LFS object stays in the
    relay's history and holds quota no record counts."""
    from huggingface_hub import HfApi
    from aadistill.runtime.hub_capacity import would_accept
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
    there = {i.path: i for i in api.get_paths_info(repo, [f"{prefix}/{k}" for k in files], repo_type="model")}
    foreign = [k for k in sorted(files) if f"{prefix}/{k}" in there
               and not _same(there[f"{prefix}/{k}"], want[k], Path(files[k]))]
    todo = [k for k in sorted(files) if f"{prefix}/{k}" not in there or k in foreign]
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
    for k in todo:
        api.upload_file(path_or_fileobj=str(files[k]), path_in_repo=f"{prefix}/{k}", repo_id=repo,
                        repo_type="model", commit_message=f"{message}: {k}")
    out["uploaded"], out["upload_seconds"] = todo, round(time.time() - t0, 1)
    t1 = time.time()
    got = _download_hashes(repo, prefix, files, token, scratch)
    return {**out, "downloaded_sha256": got, "verified": got == want, "verify_seconds": round(time.time() - t1, 1),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule": "uploaded, downloaded again into a fresh cache and re-hashed"}


def probe(prefix: str, expected: dict[str, str] | None, sizes: dict[str, int] | None = None, *,
          relay: str | None = None, token_file: Path | None = None) -> dict:
    """What the relay holds at ``prefix`` against the bytes an upload meant to write there (``expected``: rel ->
    sha256; ``sizes``: rel -> bytes), read-only. ``state``:

    * ``absent``   -- no path under the prefix and no LFS object of an intended sha256 anywhere in the repository;
    * ``complete`` -- every intended file at its path with the intended bytes (LFS: its sha256; a small file: its
      size, settled by `verify`), and nothing else under the prefix but the record's pointer;
    * ``partial``  -- some of it (a path, or an LFS object no path names yet), none of it other bytes;
    * ``foreign``  -- other bytes at an intended path, or files the upload never meant to write.

    ``held_bytes``: what the prefix and the intended LFS objects occupy (each object once). ``readable`` is True only
    when every read succeeded; an exception is the caller's ``unreadable``."""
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
    exp = dict(expected or {})
    stored = {o.file_oid: int(o.size) for o in api.list_lfs_files(repo) if o.file_oid in set(exp.values())}
    files = {}
    for k, sha in sorted(exp.items()):
        i = paths.get(f"{prefix}/{k}")
        if i is None:
            files[k] = {"present": False}
            continue
        lfs = getattr(i, "lfs", None)
        same = (lfs.sha256 == sha) if lfs is not None else (sizes is None or int(i.size) == int(sizes.get(k, -1)))
        files[k] = {"present": True, "size": int(i.size), "lfs_sha256": getattr(lfs, "sha256", None), "matches": same}
    extra = sorted(p for p in paths if p.removeprefix(prefix + "/") not in exp and p != f"{prefix}/{POINTER}")
    pointer = f"{prefix}/{POINTER}" in paths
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
            "stored_lfs_objects": stored, "held_bytes": held, "readable": True,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def verify(record: dict, *, scratch: Path | None = None, token_file: Path | None = None) -> dict:
    """Every file of ``record`` downloaded again into a fresh cache and re-hashed against ``files_sha256``: an upload
    whose answer was lost becomes the record's verified copy without sending a byte again."""
    t0 = time.time()
    want = dict(record["files_sha256"])
    got = _download_hashes(record["relay"], record["prefix"], want, _token(token_file), scratch)
    return {"downloaded_sha256": got, "verified": got == want, "verify_seconds": round(time.time() - t0, 1),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule": "downloaded again into a fresh cache and re-hashed (no upload)"}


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
    ``.../final/<sha>``); a caller never passes a prefix that holds other objects."""
    from huggingface_hub import CommitOperationDelete, HfApi
    from huggingface_hub.errors import EntryNotFoundError
    repo, base, token = record["relay"], record["prefix"], _token(token_file)
    api = HfApi(token=token)
    paths = [f"{base}/{k}" for k in sorted(set(record.get("files_sha256") or {}) | {POINTER})]
    infos = list(api.get_paths_info(repo, paths, repo_type="model"))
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


#: a durable record's own copy beside its files (``<record prefix>/record.json``): how a later attempt finds a save
#: point or a final when the pod that wrote it was lost before the dev box pulled its evidence
POINTER = "record.json"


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
    when this process ends (`_die_with_parent`)."""
    try:
        res = subprocess.run([sys.executable, str(Path(__file__).resolve()), op, json.dumps(payload)],
                             env={**os.environ, "HF_HUB_OFFLINE": "0", PARENT_ENV: str(os.getpid())},
                             capture_output=True, text=True, timeout=timeout_s)
        lines = [x for x in (res.stdout or "").splitlines() if x.startswith("{")]
        return json.loads(lines[-1]) if lines else {"verified": False, "error": (res.stderr or "")[-2000:]}
    except Exception as exc:  # noqa: BLE001
        return {"verified": False, "error": f"{type(exc).__name__}: {str(exc)[:1000]}"}


def _main(argv: list[str]) -> int:
    repo_root = Path(__file__).resolve().parents[4]
    for p in ("src", "scripts", "scripts/stages/stage-1"):
        if str(repo_root / p) not in sys.path:
            sys.path.insert(0, str(repo_root / p))
    _die_with_parent()
    op, payload = argv[0], json.loads(argv[1])
    try:
        if op == "put":
            out = put({k: Path(v) for k, v in payload["files"].items()}, payload["prefix"],
                      message=payload["message"], scratch=Path(payload["scratch"]) if payload.get("scratch") else None,
                      expected=payload.get("expected"), no_overwrite=bool(payload.get("no_overwrite")))
        elif op == "probe":
            out = probe(payload["prefix"], payload.get("expected"), payload.get("sizes"), relay=payload.get("relay"))
            out["verified"] = True                       #: the reading succeeded (its result is ``state``)
        elif op == "verify":
            out = verify(payload["record"], scratch=Path(payload["scratch"]) if payload.get("scratch") else None)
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
    print(json.dumps(out, default=str))
    return 0 if out.get("verified") else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
