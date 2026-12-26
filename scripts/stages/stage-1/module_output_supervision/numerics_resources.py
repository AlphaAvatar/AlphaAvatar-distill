#!/usr/bin/env python3
"""What MOS's numerics check (kind ``mos_numerics``) needs from its pod, read before it is spent, and where it keeps
its gradients ($0 code; registered in ``configs/stages/stage-1/module_output_supervision/numerics.json ::
resources``).

* `resource_plan`: per stage of the driver, the host objects alive at once ABOVE the process's own usage when the gate
  reads the container (the gate's reading includes the driver's interpreter and CUDA context), and the disk objects.
  Each input carries its source (derived from the registered structure, measured, or assumed with its basis). The
  peak plus a margin is the memory the gate demands; setup's footprint as the first session measured it (cgroup
  usage at the gate: setup's page cache counted as USED, never assumed reclaimable) plus that need is the container
  the pre-setup admission demands.
* `container_memory` / `disk_state`: the pod's readings -- the cgroup's limit, usage, headroom, ``memory.stat`` and
  events (v2, else v1), ``/proc/meminfo :: MemAvailable`` recorded beside them as the HOST's and never used for the
  decision; the container disk's free bytes. `memory_problems` / `disk_problems`: the gates. An unreadable or
  unlimited cgroup refuses: the host's MemAvailable is never a fallback.
* `GradStore`: fp32 gradients staged on the container disk one parameter at a time, each tensor's bytes written and
  read back unchanged (sha256 written beside them and verified on every read), the dirty pages bounded by an
  ``fdatasync`` every `SYNC_BYTES` written and the cached pages then REQUESTED reclaimed (``POSIX_FADV_DONTNEED``,
  also after each read: a request the kernel may decline; the memory trace measures what stays), so no whole
  gradient set is resident on the host or read back at once.
* `container_admission`: the runner's ``host_admission`` (called after the image identity and BEFORE setup; a
  refusal is a redraw): the provider's own answer to the create that made the drawn pod (``memoryInGb``; the REST v2
  record does not state it) against the admission threshold. Container memory is a property of the draw (the recorded 1 x L40S draws: 62 to 251 GB), not
  of the card, and ``runpodctl pod create`` takes no memory request, so it is checked as soon as the pod exists.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

GIB = 2 ** 30
#: a v1 cgroup with no limit reports a page-rounded 2^63; anything this large is no limit
UNLIMITED = 2 ** 60
#: a staged file's dirty pages are written back (fdatasync) at least this often; its cached pages are then requested
#: reclaimed (POSIX_FADV_DONTNEED), which the kernel may decline
SYNC_BYTES = 256 * 2 ** 20
PASSES = ("base", "attention", "ffn", "aux")


class ResourceError(RuntimeError):
    """A staged gradient that cannot be written, found, read whole or verified: the check stops, never guesses."""


# ---- the plan ------------------------------------------------------------------------------------------------------

def _pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def resource_plan(inputs: dict) -> dict:
    """The per-stage accounting (module docstring) from the registered inputs (``{name: {"value": ..., "source":
    ...}}``). Pure arithmetic: no reading of the pod. Bytes throughout."""
    v = {k: x["value"] for k, x in inputs.items()}
    w, terms, point_terms = int(v["width"]), int(v["terms"]), int(v["point_terms"])
    #: the trainer sizes each of its two host buffers (teacher targets, student rows) once, at the first module pass
    #: (attention: ``point_terms``), for micro-batch x (sequence length - 1) rows; the pinned allocator rounds an
    #: allocation up to a power of two and keeps a freed block cached
    def buffers(max_rows: int, student_bytes: int) -> list[int]:
        return [_pow2(point_terms * max_rows * w * 2), _pow2(point_terms * max_rows * w * student_bytes)]
    full_blocks = buffers(int(v["full_max_rows"]), 2)
    f32_blocks = buffers(int(v["cut_max_rows"]), 4)
    reg_blocks = buffers(int(v["cut_max_rows"]), 2)
    #: a released trainer's pinned blocks may stay cached: each later trainer reuses a free block of its own size
    #: class only, so the worst case keeps every block a later trainer could not reuse
    pinned_m1 = sum(full_blocks)
    cached = list(full_blocks)
    pinned_f32 = _pinned_worst(cached, f32_blocks)
    pinned_reg = _pinned_worst(cached, reg_blocks)
    #: the local reference's captures of one module pass (its aux pass, every term): per KD row, the student rows and
    #: the injected gradient in the student's output dtype, the teacher rows in bfloat16
    cap_full = int(v["full_kd_rows"]) * w * (2 + 2 + 2) * terms
    cap_f32 = int(v["cut_kd_rows"]) * w * (4 + 4 + 2) * terms
    cap_reg = int(v["cut_kd_rows"]) * w * (2 + 2 + 2) * terms
    fetch, pack = int(v["fetch_bytes"]), int(v["pack_train_bytes"])
    cut_copies = pack // 2
    digest = 2 * int(v["embedding_fp32_bytes"])            #: `driver.full_digest`: one parameter copied twice
    staging = int(v["staging_host_bytes"])
    stages = {
        "fetch": {"fetched_files_page_cache": fetch},
        "load": {"fetched_files_page_cache": fetch, "student_float32_on_host": int(v["student_fp32_bytes"]),
                 "teacher_bfloat16_on_host": int(v["teacher_bf16_bytes"]), "pack_train_arrays": pack},
        "digest_before_m1": {"fetched_files_page_cache": fetch, "pack_train_arrays": pack,
                             "parameter_copies": digest},
        "m1_full_length": {"fetched_files_page_cache": fetch, "pack_train_arrays": pack,
                           "pinned_host_buffers": pinned_m1, "local_reference_captures": cap_full,
                           "gradient_staging": staging},
        "m2_float32_cut": {"fetched_files_page_cache": fetch, "pack_train_arrays": pack, "cut_copies": cut_copies,
                           "pinned_host_buffers": pinned_f32, "local_reference_captures": cap_f32,
                           "gradient_staging": staging},
        "m2_registered_cut": {"fetched_files_page_cache": fetch, "pack_train_arrays": pack, "cut_copies": cut_copies,
                              "pinned_host_buffers": pinned_reg, "local_reference_captures": cap_reg,
                              "gradient_staging": staging},
        "final_digest": {"fetched_files_page_cache": fetch, "pack_train_arrays": pack, "cut_copies": cut_copies,
                         "pinned_host_buffers": pinned_reg, "parameter_copies": digest},
    }
    totals = {k: sum(x.values()) for k, x in stages.items()}
    peak_stage = max(totals, key=totals.get)
    need = totals[peak_stage] + int(v["margin_bytes"])
    g = int(v["trainable_fp32_bytes"])
    #: the staging order (`numerics_driver.measure`): a reference measurement keeps its four passes; the compared one
    #: reads each of them right after its own pass, drops it and writes its own (base, attention, ffn), so at most
    #: four sets are on disk; its aux gradient stays on the device for its Gram
    disk_peak = 4 * g + fetch
    disk_need = disk_peak + int(v["disk_margin_bytes"])
    return {
        "host_stages_bytes": stages, "host_stage_totals_bytes": totals, "host_peak_stage": peak_stage,
        "host_need_bytes": need,
        "container_min_bytes": int(v["setup_gate_usage_bytes"]) + need,
        "disk": {"staged_sets_at_most": 4, "staged_peak_bytes_at_most": 4 * g, "fetched_bytes": fetch,
                 "need_free_bytes": disk_need,
                 "quota_need_bytes": int(v["setup_disk_bytes"]) + disk_need},
        "io": {"written_bytes_at_most": 14 * g, "read_bytes_at_most": 20 * g, "hashed_bytes_at_most": 34 * g,
               "rule": "per measurement pair: the reference writes its 4 passes and reads 3 for its Gram; the "
                       "compared one reads the reference's 4, writes 3 and reads them for its Gram (7 written, 10 "
                       "read); two pairs (M1, M2); a parameter without a gradient in a pass (the last block's FFN in "
                       "the attention pass) writes and reads nothing, so these are bounds"},
    }


def _pinned_worst(cached: list[int], blocks: list[int]) -> int:
    """Pinned bytes resident once a trainer needing ``blocks`` exists beside the cached free blocks (reused only by a
    request of the same size class); ``cached`` grows by the blocks that could not be reused."""
    free = list(cached)
    for b in blocks:
        if b in free:
            free.remove(b)
        else:
            cached.append(b)
    return sum(cached)


def plan_problems(d: dict, kind_disk_gb: int) -> list[str]:
    """The registration against its derivation, and the container disk quota the session requests at create (the
    one quota known before a pod exists) against the plan's disk need beside setup's bound."""
    r = d.get("resources") or {}
    bad = []
    try:
        plan = resource_plan(r["inputs"])
    except (KeyError, TypeError, ValueError) as exc:
        return [f"the resource plan's inputs do not derive: {exc!r}"]
    if r.get("plan") != plan:
        bad.append("numerics.json :: resources.plan is not resource_plan(resources.inputs)")
    if int(kind_disk_gb) * 10 ** 9 < plan["disk"]["quota_need_bytes"]:
        bad.append(f"the kind's {kind_disk_gb} GB Container Disk is less than setup's bound plus the check's disk need "
                   f"({plan['disk']['quota_need_bytes'] / 1e9:.1f} GB)")
    return bad


# ---- the pod's readings ---------------------------------------------------------------------------------------------

def _read(p: Path) -> str | None:
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def _int(s: str | None) -> int | None:
    try:
        return None if s is None else int(s)
    except ValueError:
        return None


def _kv(p: Path) -> dict:
    out = {}
    for line in (_read(p) or "").splitlines():
        k, _, val = line.partition(" ")
        x = _int(val.strip())
        if k and x is not None:
            out[k] = x
    return out


def mem_available_bytes(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    for line in (_read(meminfo) or "").splitlines():
        if line.startswith("MemAvailable:"):
            x = _int(line.split()[1])
            return None if x is None else x * 1024
    return None


def container_memory(root: Path = Path("/sys/fs/cgroup"), meminfo: Path = Path("/proc/meminfo")) -> dict:
    """The container's memory as its cgroup states it (module docstring); ``problems`` names whatever could not be
    read. ``headroom_bytes`` is the limit less the usage: page cache counts as used."""
    root = Path(root)
    out = {"cgroup": None, "limit_bytes": None, "current_bytes": None, "headroom_bytes": None, "peak_bytes": None,
           "stat": {}, "events": {}, "host_mem_available_bytes": mem_available_bytes(meminfo),
           "host_mem_available_note": "the host machine's, not the container's: recorded, never used", "problems": []}
    if (root / "memory.max").is_file():
        out["cgroup"] = "v2"
        raw, cur = _read(root / "memory.max"), _int(_read(root / "memory.current"))
        out.update(stat=_kv(root / "memory.stat"), events=_kv(root / "memory.events"),
                   peak_bytes=_int(_read(root / "memory.peak")))
    elif (root / "memory" / "memory.limit_in_bytes").is_file():
        out["cgroup"] = "v1"
        m = root / "memory"
        raw, cur = _read(m / "memory.limit_in_bytes"), _int(_read(m / "memory.usage_in_bytes"))
        out.update(stat=_kv(m / "memory.stat"), events={"failcnt": _int(_read(m / "memory.failcnt"))},
                   peak_bytes=_int(_read(m / "memory.max_usage_in_bytes")))
    else:
        out["problems"].append("no cgroup memory controller is readable (neither memory.max nor "
                               "memory/memory.limit_in_bytes)")
        return out
    limit = None if raw in (None, "max") else _int(raw)
    if limit is not None and limit >= UNLIMITED:
        limit = None
    if limit is None:
        out["problems"].append(f"the cgroup states no finite memory limit ({raw!r}): the container's memory is "
                               "unknown")
    if cur is None:
        out["problems"].append("the cgroup's memory usage is unreadable")
    out.update(limit_bytes=limit, current_bytes=cur)
    if limit is not None and cur is not None:
        out["headroom_bytes"] = limit - cur
    return out


def memory_problems(m: dict, need_bytes: int) -> list[str]:
    """The gate: the container's limit and usage read, and the headroom at least the plan's need. Never the host's
    MemAvailable: an unread or unlimited cgroup refuses."""
    if m.get("problems") or m.get("headroom_bytes") is None:
        return [f"the container's memory could not be read ({'; '.join(m.get('problems') or ['no headroom'])}): the "
                "check refuses (an unread gate is never passed, and the host's MemAvailable is not the container's)"]
    if m["headroom_bytes"] < int(need_bytes):
        return [f"the container gives {m['headroom_bytes'] / GIB:.1f} GiB (limit {m['limit_bytes'] / GIB:.1f} GiB less "
                f"usage {m['current_bytes'] / GIB:.1f} GiB, page cache counted as used), less than the check's "
                f"{int(need_bytes) / GIB:.1f} GiB"]
    return []


def disk_state(path: Path) -> dict:
    try:
        s = os.statvfs(Path(path))
    except OSError as exc:
        return {"path": str(path), "total_bytes": None, "free_bytes": None, "problems": [f"statvfs failed: {exc}"]}
    return {"path": str(path), "total_bytes": s.f_blocks * s.f_frsize, "free_bytes": s.f_bavail * s.f_frsize,
            "problems": []}


def disk_problems(disk: dict, need_bytes: int) -> list[str]:
    if disk.get("problems") or disk.get("free_bytes") is None:
        return [f"the container disk could not be read ({'; '.join(disk.get('problems') or ['no free bytes'])}): the "
                "check refuses"]
    if disk["free_bytes"] < int(need_bytes):
        return [f"the container disk has {disk['free_bytes'] / 1e9:.1f} GB free, less than the check's "
                f"{int(need_bytes) / 1e9:.1f} GB (the fetched inputs and at most four staged gradient sets)"]
    return []


STAT_KEYS = ("anon", "file", "shmem", "kernel", "file_dirty", "file_writeback", "active_file", "inactive_file",
             "unevictable", "rss", "cache", "mapped_file", "dirty", "writeback")


def snapshot(label: str, work: Path, root: Path = Path("/sys/fs/cgroup")) -> dict:
    """One point of the memory trace: the cgroup's usage, its main categories, events and peak, the container disk's
    free bytes, the pinned host allocator's statistics when torch has them. A record, never a gate: it does not
    raise (what could not be read is recorded as its error)."""
    out = {"label": label, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        m = container_memory(root)
        stat = m.get("stat") or {}
        out.update(current_bytes=m.get("current_bytes"), limit_bytes=m.get("limit_bytes"),
                   peak_bytes=m.get("peak_bytes"), stat={k: stat[k] for k in STAT_KEYS if k in stat},
                   events=m.get("events") or {}, disk_free_bytes=disk_state(work).get("free_bytes"))
    except Exception as exc:                                       # noqa: BLE001
        out["error"] = repr(exc)[:200]
    try:
        import torch
        if torch.cuda.is_available() and hasattr(torch.cuda, "host_memory_stats"):
            st = torch.cuda.host_memory_stats()
            out["pinned_host"] = {k: st[k] for k in st if "allocated_bytes" in k or "reserved_bytes" in k}
    except Exception as exc:                                       # noqa: BLE001
        out["pinned_host_error"] = repr(exc)[:200]
    return out


def free_host_cache(device) -> dict:
    """After a trainer is released: the CUDA caching allocator emptied and, when torch has it, the pinned host
    allocator's cached blocks returned (`torch._C._host_emptyCache`). Values computed are untouched."""
    import gc
    import torch
    gc.collect()
    out = {"host_empty_cache": False}
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        fn = getattr(torch._C, "_host_emptyCache", None)
        if fn is not None:
            fn()
            out["host_empty_cache"] = True
    return out


# ---- the gradient store ---------------------------------------------------------------------------------------------

class GradStore:
    """fp32 gradients on the container disk, one file per (measurement, pass), one parameter at a time (module
    docstring). ``write`` stages a pass from the parameters' ``.grad``; ``read`` returns one parameter's tensor
    (on the host, fp32, its bytes as written) or None for a parameter that had no gradient; ``delete`` drops a
    consumed pass. Every failure is a `ResourceError`."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index: dict[tuple[str, str], dict] = {}
        self.stats = {"written_bytes": 0, "read_bytes": 0, "live_bytes": 0, "peak_live_bytes": 0, "files_written": 0,
                      "peak_live_files": 0, "reads": 0, "write_seconds": 0.0, "read_seconds": 0.0,
                      "hash_seconds": 0.0}

    def path(self, tag: str, k: str) -> Path:
        return self.root / f"{tag}.{k}.f32"

    def write(self, tag: str, k: str, named) -> None:
        import torch
        p = self.path(tag, k)
        idx, off, since = {}, 0, 0
        t0 = time.time()
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        except OSError as exc:
            raise ResourceError(f"staging {p.name}: {exc}") from exc
        try:
            for n, prm in named:
                g = prm.grad
                if g is None:
                    idx[n] = None
                    continue
                if g.dtype != torch.float32:
                    raise ResourceError(f"staging {p.name}: {n}'s gradient is {g.dtype}, not float32")
                t = g.detach().to("cpu", copy=True).contiguous()
                b = memoryview(t.numpy()).cast("B")
                h0 = time.time()
                digest = hashlib.sha256(b).hexdigest()
                self.stats["hash_seconds"] += time.time() - h0
                done = 0
                while done < b.nbytes:
                    done += os.write(fd, b[done:])
                idx[n] = {"offset": off, "nbytes": b.nbytes, "shape": list(t.shape), "sha256": digest}
                off += b.nbytes
                since += b.nbytes
                del t, b
                if since >= SYNC_BYTES:
                    _settle(fd)
                    since = 0
            _settle(fd)
        except OSError as exc:
            raise ResourceError(f"staging {p.name}: {exc}") from exc
        finally:
            os.close(fd)
        self.index[(tag, k)] = idx
        st = self.stats
        st["write_seconds"] += time.time() - t0
        st["written_bytes"] += off
        st["files_written"] += 1
        st["live_bytes"] += off
        st["peak_live_bytes"] = max(st["peak_live_bytes"], st["live_bytes"])
        st["peak_live_files"] = max(st["peak_live_files"], len(self.index))

    def read(self, tag: str, k: str, name: str):
        import numpy as np
        import torch
        idx = self.index.get((tag, k))
        if idx is None:
            raise ResourceError(f"{tag}.{k} was never staged or was already dropped")
        if name not in idx:
            raise ResourceError(f"{tag}.{k} holds no entry for {name}")
        e = idx[name]
        if e is None:
            return None
        p = self.path(tag, k)
        t0 = time.time()
        buf = np.empty(e["nbytes"] // 4, dtype=np.float32)
        mv = memoryview(buf).cast("B")
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError as exc:
            raise ResourceError(f"reading {p.name}: {exc}") from exc
        try:
            got = 0
            while got < e["nbytes"]:
                n = os.preadv(fd, [mv[got:]], e["offset"] + got)
                if n <= 0:
                    raise ResourceError(f"reading {p.name}: {name} is truncated ({got} of {e['nbytes']} bytes)")
                got += n
            _drop(fd, e["offset"], e["nbytes"])
        except OSError as exc:
            raise ResourceError(f"reading {p.name}: {exc}") from exc
        finally:
            os.close(fd)
        h0 = time.time()
        ok = hashlib.sha256(mv).hexdigest() == e["sha256"]
        self.stats["hash_seconds"] += time.time() - h0
        if not ok:
            raise ResourceError(f"reading {p.name}: {name}'s bytes are not the ones written (sha256 differs)")
        self.stats["read_bytes"] += e["nbytes"]
        self.stats["reads"] += 1
        self.stats["read_seconds"] += time.time() - t0
        return torch.from_numpy(buf).view(*e["shape"]) if e["shape"] else torch.from_numpy(buf).view(())

    def delete(self, tag: str, k: str) -> None:
        idx = self.index.pop((tag, k), None)
        if idx is None:
            raise ResourceError(f"{tag}.{k} was never staged or was already dropped")
        self.stats["live_bytes"] -= sum(e["nbytes"] for e in idx.values() if e is not None)
        try:
            self.path(tag, k).unlink()
        except OSError as exc:
            raise ResourceError(f"dropping {tag}.{k}: {exc}") from exc

    def close(self) -> dict:
        """Every staged file removed (a failure's too); the statistics returned."""
        for tag, k in list(self.index):
            try:
                self.delete(tag, k)
            except ResourceError:
                pass
        for q in self.root.glob("*.f32"):
            try:
                q.unlink()
            except OSError:
                pass
        try:
            self.root.rmdir()
        except OSError:
            pass
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.stats.items()}


def _settle(fd: int) -> None:
    os.fdatasync(fd)
    _drop(fd, 0, 0)


def _drop(fd: int, offset: int, length: int) -> None:
    """Request that the kernel reclaim a range's cached pages. A request: a filesystem that declines it costs page
    cache (the memory trace shows it), never a staged gradient, so its refusal is not an error."""
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


# ---- admission before setup ----------------------------------------------------------------------------------------

def created_record(scr: Path, pod_id: str) -> dict | None:
    """The provider's own answer to the create that made ``pod_id``: the runner writes each create's answer to
    ``<scr>/create_raw_d<draw>_a<attempt>.txt`` before anything else happens to the pod; the one whose ``id`` is this
    pod's. ``GET /v2/pods/{id}`` does not state the container's memory (mos_numerics_20261226_165432: three draws
    refused on it), the create answer does (``memoryInGb``)."""
    for f in sorted(Path(scr).glob("create_raw_d*_a*.txt"), key=lambda q: q.stat().st_mtime, reverse=True):
        t = _read(f) or ""
        i, k = t.find("{"), t.rfind("}")
        if i < 0 or k <= i:
            continue
        try:
            doc = json.loads(t[i:k + 1])
        except ValueError:
            continue
        if isinstance(doc, dict) and str(doc.get("id")) == str(pod_id):
            return doc
    return None


def container_admission(image_digest: str, *, scr: Path, min_bytes: int, provider=None) -> tuple[bool, str]:
    """The runner's ``host_admission`` for this kind (module docstring): the drawn pod's container memory against
    ``min_bytes``, from the provider's answer to the create that made it (`created_record`), else its REST v2 record
    when that states it. ``memoryInGb`` is read as GB (10^9 bytes), the smaller reading of the unit. A missing pod id
    or no stated memory is not admitted."""
    pid_file = Path(scr) / "pod_id"
    pid = _read(pid_file)
    if not pid:
        return False, f"no pod id at {pid_file}: the drawn container's memory cannot be read"
    rec, err, source = created_record(scr, pid), None, "the create answer"
    if rec is None or "memoryInGb" not in rec:
        source = "GET /v2/pods"
        if provider is None:
            from aadistill.infrastructure.provider import RunPodProvider, read_api_key
            provider = RunPodProvider(read_api_key(str(Path("~/.runpod/config.toml").expanduser())))
        try:
            rec = provider.pod_record(pid)
        except Exception as exc:                                   # noqa: BLE001
            rec, err = None, repr(exc)[:200]
    mem = (rec or {}).get("memoryInGb")
    if isinstance(mem, bool) or not isinstance(mem, (int, float)) or not math.isfinite(mem) or mem <= 0:
        return False, (f"neither the create answer nor the provider's record of {pid} states its container memory "
                       f"({mem!r}{'; ' + err if err else ''}): not admitted")
    have = int(mem * 10 ** 9)
    if have < int(min_bytes):
        return False, (f"{pid}'s container has {mem} GB ({source}), below the check's {int(min_bytes) / 1e9:.1f} GB "
                       f"(setup's footprint plus the plan's peak): not admitted")
    return True, f"{pid}'s container has {mem} GB ({source}), at least the check's {int(min_bytes) / 1e9:.1f} GB"


def main(argv=None) -> int:
    import argparse
    import sys
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", required=True, help="a JSON file of resource inputs")
    a = ap.parse_args(argv)
    json.dump(resource_plan(json.loads(Path(a.inputs).read_text())), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
