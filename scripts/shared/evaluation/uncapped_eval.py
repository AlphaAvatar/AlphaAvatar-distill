"""Uncapped (P18) behavioural evaluation on vLLM, batched, with a semantic stop.

Same measurement contract as `unrestricted_pilot.py` — allowance is
`context - prompt`, no artificial token budget, complete raw output kept for
every sample, and both non-EOS outcomes recorded as right-censored — but it
drives many requests through one engine pass instead of one at a time. The
pilot's concurrency of 1 exists to make paired waves comparable across
checkpoints; here the comparison is between checkpoints evaluated with
identical settings, and 25 checkpoints x ~176 prompts is not reachable serially.

Degeneration remains a *semantic* stop, not a token budget: a model in a
repetition loop never emits EOS, so the remaining context buys no information
beyond "it degenerated". Each request is checked independently every
`--check-every` new tokens and aborted on its own evidence, and the outcome is
recorded as its own class.

    python scripts/shared/evaluation/uncapped_eval.py \
        --model <ckpt> --label <arm> \
        --prompts data/stages/stage-3/eval_behavior_v0/prompts.jsonl \
        --out artifacts/stages/stage-3/eval/<arm>_behavior_uncapped.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
#: `scripts` too: the experiment instances live under `experiments.`
#: since the core/application separation, and this file is also run as
#: a subprocess with a caller-set PYTHONPATH.
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from aadistill.initialization.planning.generation import (
    CONTEXT_RESOLUTION_RULE,
    GENERATION_DTYPE,
    MAX_TOKENS_RULE,
    STOP_ID_DERIVATION_RULE,
    SYSTEM_INJECTION_RULE,
    TOKENIZER_SOURCE_CHECKPOINT,
    generation_runtime_fingerprint,
)
from shared.source_sets import generation_source_digest

#: The sampling parameters, defined once and used both to build SamplingParams
#: and to describe the run in its summary. Two copies could disagree, and a
#: summary that disagrees with the call is worse than one that omits the field:
#: a protocol reconstructed from it would be confidently wrong.
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "detokenize": False}


def tokenizer_files_sha256(source: str) -> str | None:
    """Hash the tokenizer files of a local checkpoint directory.

    Same convention as `scripts/shared/pod/autoinit_engine_probe.py`: the concatenated
    bytes of the sorted `tokenizer*.json` files. Defined here so the Stage-0
    probe and every evaluation wave produce a comparable value; a hub id (rather
    than a directory) has no local files and yields `None`, which the strict
    reconstruction then treats as no evidence.
    """
    directory = Path(source)
    if not directory.is_dir():
        return None
    files = sorted(directory.glob("tokenizer*.json"))
    if not files:
        return None
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def model_config(model, **kw):
    """The model's Hugging Face config, a custom model family's included: its classes are registered first
    (`register_custom_model_families`, idempotent). vLLM registers them too, through its general plugins, but only
    once its engine is built -- after a runner has read the config. A stock model reads exactly as before."""
    from transformers import AutoConfig
    from aadistill.initialization.adapters.families import register_custom_model_families
    register_custom_model_families()
    return AutoConfig.from_pretrained(model, **kw)


def resolve_context(cfg, override: int | None, trained_context: int | None) -> dict:
    """Resolve the effective context and return the derivation, not just a number.

    `config.max_position_embeddings` is 262,144 for this student because it
    inherits the Qwen3 geometry — but the student was trained exclusively on
    `block_len` 8,192 blocks and has never seen a position beyond that. Running
    it to 262k does not measure it more faithfully; it spends ~97% of the
    compute on a regime it was never trained for, and one wave cost an hour of
    L40S time when we tried (2026-08-02).

    So the *runtime effective* context is the trained context, and the
    derivation is recorded with every result. Output described this way must
    never be reported as a 262K-context evaluation.
    """
    arch_ctx = int(cfg.max_position_embeddings)
    scaling = getattr(cfg, "rope_scaling", None) or {}
    if isinstance(scaling, dict) and scaling.get("factor"):
        arch_ctx = int(arch_ctx * float(scaling["factor"]))
    if override:
        ctx, source = int(override), "cli:--context-len"
    elif trained_context:
        ctx, source = min(int(trained_context), arch_ctx), "trained_block_len"
    else:
        ctx, source = arch_ctx, "config:max_position_embeddings"
    return {"resolved_context": ctx, "context_source": source,
            "config_max_position_embeddings": int(cfg.max_position_embeddings),
            "rope_scaling_factor": (scaling or {}).get("factor"),
            "architectural_context": arch_ctx,
            "trained_context": trained_context,
            # Recorded so the resolution can be reconstructed from a summary
            # rather than inferred: `rule` is the shared constant the protocol
            # identity compares, and the override is explicit even when unused.
            "context_len_override": int(override) if override else None,
            "rule": CONTEXT_RESOLUTION_RULE,
            "note": ("effective context is the TRAINED context; this is not a "
                     "262K-context evaluation")
            if source == "trained_block_len" else None}


def resolve_stop_ids(model: str, tok, cfg, revision: str | None = None) -> list[int]:
    """Native stopping semantics come from the model's own generation_config."""
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    cfg_eos = getattr(cfg, "eos_token_id", None)
    cfg_eos = cfg_eos if isinstance(cfg_eos, (list, tuple)) else [cfg_eos]
    try:
        from transformers import GenerationConfig
        gen_eos = GenerationConfig.from_pretrained(
            model, revision=revision).eos_token_id
        gen_eos = gen_eos if isinstance(gen_eos, (list, tuple)) else [gen_eos]
    except Exception:
        gen_eos = []
    return sorted({i for i in (*cfg_eos, *gen_eos, im_end, tok.eos_token_id)
                   if isinstance(i, int)})


def _pct(values, q: float):
    v = sorted(values)
    return v[min(len(v) - 1, int(len(v) * q))] if v else None


def engine_config(llm, ctx: int, gpu_mem_util: float) -> dict:
    """The vLLM knobs that decide batching, read back from the live engine.

    Read rather than assumed: `max_num_seqs` and `max_num_batched_tokens` are
    never set by this script, so they are whatever the installed vLLM defaults
    to, and that default is what actually caps the batch. Recording them is the
    difference between "the evaluator batches" and "the evaluator batched 37
    sequences because the scheduler said so".
    """
    out = {"max_model_len": ctx, "gpu_memory_utilization": gpu_mem_util,
           # The dtype the engine was ASKED for, through the one name the
           # protocol identity also uses. `dtype_engine` below is what the live
           # engine reports, kept as evidence beside it rather than in place of
           # it: `str(torch.bfloat16)` is not the string a protocol declares.
           "dtype": GENERATION_DTYPE, "dtype_engine": None,
           "max_num_seqs": None, "max_num_batched_tokens": None,
           "vllm_version": None, "enforce_eager": None}
    try:
        import vllm
        out["vllm_version"] = getattr(vllm, "__version__", None)
    except Exception:
        pass
    for path in (("vllm_config", "scheduler_config"),
                 ("llm_engine", "vllm_config", "scheduler_config"),
                 ("llm_engine", "scheduler_config")):
        obj = llm
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is None:
            continue
        for key in ("max_num_seqs", "max_num_batched_tokens"):
            if getattr(obj, key, None) is not None:
                out[key] = getattr(obj, key)
        break
    for path in (("vllm_config", "model_config"),
                 ("llm_engine", "model_config")):
        obj = llm
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            out["enforce_eager"] = getattr(obj, "enforce_eager", None)
            dtype = getattr(obj, "dtype", None)
            out["dtype_engine"] = None if dtype is None else str(dtype)
            break
    return out


def tool_schemas(sample: dict):
    """The sample's `tools`, in the shape `apply_chat_template` requires.

    The battery stores this field as a JSON STRING — all 100 samples of the
    tool group do — and `apply_chat_template` accepts a list of JSON schemas or
    callables, never a string. C1 attempt 17 trained all six formal probes over
    ten hours and then raised here on the first tool prompt, before generating a
    single token, for $11.19 and no measurement.

    `scripts/shared/data/battery_render.py` has always done this conversion:

        parsed_tools = json.loads(tools) if isinstance(tools, str) else tools

    Two renderers over one battery, and only the scoring one parsed. The
    pre-provider renderer-parity gate reported 7/7 groups PASS and 190 prompts
    re-rendered byte for byte, truthfully, about the renderer that does not
    generate.

    This is an INPUT REPRESENTATION repair and nothing else: a JSON-encoded
    schema becomes the equivalent parsed structure. Tool contents, messages,
    system injection, chat template, sampling, context resolution, tokenizer and
    scoring are untouched, and the battery is not edited to suit the evaluator.
    """
    tools = sample.get("tools")
    return json.loads(tools) if isinstance(tools, str) else tools


def gpu_sample() -> dict:
    """One nvidia-smi sample. Cheap, and it is the only utilization evidence."""
    import subprocess
    try:
        q = ("utilization.gpu,utilization.memory,memory.used,memory.total,"
             "power.draw,clocks.sm")
        raw = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip()
        vals = [v.strip() for v in raw.split(",")]
        return dict(zip(q.split(","), vals))
    except Exception as e:  # never let instrumentation break a paid run
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompts", required=True, nargs="+",
                    help="one or more prompt files. Several files are run through "
                         "ONE engine instance: loading the engine per set cost "
                         "~1.75 min each in Experiment 1, which with the "
                         "seven-set capability battery would be ~12 min of pure "
                         "init per checkpoint.")
    ap.add_argument("--out-dir", default=None,
                    help="with several prompt files, write <stem>.json here "
                         "instead of a single --out")
    ap.add_argument("--tokenizer", default=None,
                    help="defaults to the checkpoint's own tokenizer")
    ap.add_argument("--context-len", type=int, default=None,
                    help="explicit override; bypasses the trained-context rule")
    ap.add_argument("--trained-context", type=int, default=8192,
                    help="the block_len the student was trained on; the runtime "
                         "effective context is derived from this, not from the "
                         "architectural max_position_embeddings")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="the engine's concurrent-sequence limit (vLLM max_num_seqs); omitted, the engine default. "
                         "An execution knob: how many requests share the KV cache at once, never what one generates")
    ap.add_argument("--check-every", type=int, default=256)
    ap.add_argument("--no-degeneration-stop", action="store_true")
    ap.add_argument("--system", default="You are a helpful Assistant.",
                    help="mandatory project system message (protocol, not a variable)")
    # Additive: the defaults below reproduce the frozen behaviour exactly. They
    # exist so a reference model can also be run under ITS OWN chat protocol,
    # which is a different question from how our student is evaluated.
    ap.add_argument("--protocol", choices=("project", "native"), default="project",
                    help="'native' skips the project system injection and applies "
                         "the model's own template defaults")
    ap.add_argument("--chat-template-kwargs", default="{}",
                    help='JSON passed to apply_chat_template, e.g. '
                         '\'{"enable_thinking": true}\'')
    ap.add_argument("--revision", default=None,
                    help="pin the model revision (reference models)")
    ap.add_argument("--decoding", default=None,
                    help="a decoding protocol file (configs/shared/evaluation/decoding/); "
                         "omitted, the frozen greedy SAMPLING above is used unchanged")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stream-completed", default=None,
                    help="a directory: each finished sample's record (the line the generations file will hold) is "
                         "appended to <dir>/<prompts stem>.stream.jsonl the moment it finishes, one complete flushed "
                         "line, so a run that stops early leaves every finished sample behind. Additive: nothing "
                         "generated, sampled or scored changes")
    ap.add_argument("--gpu-sample-every", type=int, default=200,
                    help="scheduler steps between nvidia-smi samples")
    ap.add_argument("--diagnostics", action="store_true",
                    help="record engine settings, concurrency samples, effective "
                         "batch size and GPU utilization alongside the results")
    args = ap.parse_args()
    if not args.out and not args.out_dir:
        raise SystemExit("one of --out or --out-dir is required")
    if len(args.prompts) > 1 and not args.out_dir:
        raise SystemExit("--out-dir is required with several prompt files")

    from aadistill.evaluation import degeneration  # noqa: E402
    from aadistill.infrastructure.env import library_versions  # noqa: E402
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from aadistill.evaluation.behavior import (  # noqa: E402
        aggregate, behavior_score, score_sample, template_opens_think, template_think_state,
    )

    rev = {"revision": args.revision} if args.revision else {}
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model,
                                        **({} if args.tokenizer else rev))
    cfg = model_config(args.model, **rev)
    ctx_info = resolve_context(cfg, args.context_len, args.trained_context)
    ctx = ctx_info["resolved_context"]
    stop_ids = resolve_stop_ids(args.model, tok, cfg, args.revision)
    print(f"[{args.label}] effective context {ctx} "
          f"(source {ctx_info['context_source']}, architectural "
          f"{ctx_info['architectural_context']}); stop ids {stop_ids}", flush=True)

    template_kwargs = json.loads(args.chat_template_kwargs)
    from shared.evaluation import decoding as DEC  # noqa: E402
    protocol = DEC.load(args.decoding) if args.decoding else None
    if protocol and int(protocol["samples_per_item"]) != 1:
        raise SystemExit("this runner generates one sample per item; the protocol asks for "
                         f"{protocol['samples_per_item']}")
    #: the ONE dict the engine call and the summary both read
    sampling_used = (dict(SAMPLING) if protocol is None
                     else {**DEC.sampling(protocol), "detokenize": False})

    # The generation protocol's own identity, recorded once and written into
    # every summary. Purely additive: nothing here changes what is generated.
    # It exists so the protocol these rollouts were produced under can be
    # RECONSTRUCTED from the rollouts, instead of being asserted by whoever
    # reads them — see RecoveryGenerationProtocolFingerprint.from_run_summaries.
    #
    # `image_digest` is not observable inside a container; it arrives through
    # AADISTILL_IMAGE_DIGEST, the same launcher-supplied value the preflight's
    # Stage-0 attestation uses. Absent, the runtime is unpinned and the strict
    # reconstruction fails closed rather than assuming a pod.
    gen_runtime = generation_runtime_fingerprint(
        os.environ.get("AADISTILL_IMAGE_DIGEST") or None)
    identity = {
        "generation_source_digest": generation_source_digest(REPO_ROOT)["digest"],
        "generation_source_set_version": 1,
        "degeneration_source_digest": hashlib.sha256(
            (REPO_ROOT / "src/aadistill/evaluation/degeneration.py").read_bytes()
        ).hexdigest(),
        "runtime": gen_runtime.as_dict(),
        "runtime_digest": gen_runtime.digest,
        "system_injection_rule": SYSTEM_INJECTION_RULE,
        "stop_id_derivation_rule": STOP_ID_DERIVATION_RULE,
        "chat_template_kwargs_json": json.dumps(template_kwargs, sort_keys=True),
        "image_digest_source": ("env AADISTILL_IMAGE_DIGEST"
                                if os.environ.get("AADISTILL_IMAGE_DIGEST")
                                else "ABSENT — runtime is not pinned"),
    }
    t_init = time.time()
    llm = LLM(model=args.model, dtype=GENERATION_DTYPE, max_model_len=ctx,
              gpu_memory_utilization=args.gpu_mem_util,
              **({"revision": args.revision} if args.revision else {}),
              **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}))
    eng = llm.llm_engine
    init_seconds = round(time.time() - t_init, 1)
    engine_settings = engine_config(llm, ctx, args.gpu_mem_util)
    print(f"[{args.label}] engine ready in {init_seconds}s: {engine_settings}",
          flush=True)

    def make_record(st: dict, stem: str) -> dict:
        """One sample's record, built when its request ends (`seconds`: from its submission to that moment)."""
        s_ = st["sample"]
        gen = st["gen"]
        dt = time.time() - st["t0"]
        hit_ctx = len(gen) >= st["allowance"]
        ended_stop = bool(gen) and gen[-1] in stop_ids
        raw = tok.decode(gen, skip_special_tokens=False)
        reason = ("eos" if ended_stop else
                  "degeneration" if st["degen"] else
                  "context_limit" if hit_ctx else st["finish"] or "unknown")
        rec = {
            "id": s_["id"], "label": args.label, "group": s_.get("group"),
            "source": s_.get("source"), "prompt_tokens": len(st["p_ids"]),
            "system_source": st["system_source"],
            "think_preopened": st["think_preopened"], "think_state": st["think_state"],
            "context_len": ctx, "context_resolution": ctx_info,
            "generation_allowance": st["allowance"],
            "generated_tokens": len(gen), "stop_reason": reason,
            "degeneration_triggered": st["degen"] is not None,
            "degeneration_kind": (st["degen"] or {}).get("kind"),
            "natural_termination": reason == "eos",
            "context_limit_reached": reason == "context_limit",
            # Neither a context hit nor a degeneration abort observed the
            # model's own stopping decision, so both are right-censored.
            "right_censored": reason in ("context_limit", "degeneration"),
            "degeneration": st["degen"], "vllm_finish_reason": st["finish"],
            "ttft_seconds": round(st["ttft"], 3) if st["ttft"] else None,
            "seconds": round(dt, 2), "raw": raw,
        }
        if protocol:
            rec["sampling_seed"] = st["seed"]
            rec["output_token_ids"] = list(gen)
        if stream_dir is not None:
            with open(stream_dir / f"{stem}.stream.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
        return rec

    def write_atomic(path: Path, text: str) -> None:
        tmp = path.with_name(f".{path.name}.partial")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    stream_dir = Path(args.stream_completed) if args.stream_completed else None
    if stream_dir is not None:
        stream_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for prompts_path in args.prompts:
        stem = Path(prompts_path).stem
        samples = [json.loads(l)
                   for l in Path(prompts_path).read_text().splitlines() if l.strip()]
        pending = {}
        for s in samples:
            turns = [m for m in s["messages"] if m["role"] != "assistant"]
            # A system message is mandatory (project protocol), but the sample's
            # own system prompt is PRESERVED when it has one — the rule the
            # corpus was generated under. Injecting unconditionally rendered two
            # `<|im_start|>system` turns for the 6 behaviour prompts that carry
            # their own, a context the model never saw in training.
            has_system = any(m.get("role") == "system" for m in turns)
            inject = args.system and not has_system and args.protocol == "project"
            if inject:
                turns = [{"role": "system", "content": args.system}] + turns
            prompt = tok.apply_chat_template(turns, tools=tool_schemas(s),
                                             tokenize=False,
                                             add_generation_prompt=True,
                                             **template_kwargs)
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            # Whether the template already opened <think> is a property of the
            # PROMPT, and the scorer needs it to judge the continuation. Record
            # it per sample rather than leaving a later reader to guess.
            preopened = template_opens_think(prompt)
            think_state = template_think_state(prompt)
            allowance = ctx - len(p_ids)
            if allowance <= 0:
                raise SystemExit(
                    f"{s['id']}: prompt {len(p_ids)} leaves no room in {ctx}")
            rid = f"{args.label}::{Path(prompts_path).stem}::{s['id']}"
            # `detokenize=False` skips vLLM's incremental detokenization, which
            # this evaluator never reads — the record is decoded once from the
            # final token ids. It changes no sampling semantics.
            seed = (DEC.request_seed(protocol, Path(prompts_path).stem, s["id"])
                    if protocol else None)
            params = SamplingParams(max_tokens=allowance, stop_token_ids=stop_ids,
                                    **sampling_used, **({"seed": seed} if protocol else {}))
            eng.add_request(rid, {"prompt_token_ids": p_ids}, params)
            pending[rid] = {"sample": s, "rid": rid, "p_ids": p_ids, "allowance": allowance, "seed": seed,
                            "system_source": ("sample" if has_system
                                              else ("default" if inject
                                                    else "none")),
                            "think_preopened": preopened, "think_state": think_state,
                            "gen": [], "n_gen": 0, "last_check": 0, "degen": None,
                            "finish": None, "t0": time.time(), "ttft": None}
        t_wave = time.time()
        done, conc, step_s, gpu_samples = {}, [], [], []
        steps = 0
        t_prev = time.time()
        while eng.has_unfinished_requests():
            outs = eng.step()
            now = time.time()
            step_s.append(now - t_prev)
            t_prev = now
            steps += 1
            conc.append(len(outs))
            # Sample utilization *during* the wave, not after it. One sample at
            # the end says nothing about starvation while decoding.
            if args.diagnostics and steps % args.gpu_sample_every == 0:
                gpu_samples.append({"step": steps, **gpu_sample()})
            for out in outs:
                st = pending.get(out.request_id)
                if st is None:
                    continue
                # Track the LENGTH per step, not a copy of the whole token list.
                # The old line rebuilt every running request's full token list on
                # every scheduler step — O(sum of L^2) list copies on the decode
                # critical path. The tokens are materialised only when something
                # actually reads them: the degeneration check, or completion.
                st["n_gen"] = len(out.outputs[0].token_ids)
                if st["ttft"] is None and st["n_gen"]:
                    st["ttft"] = time.time() - st["t0"]
                if out.finished:
                    st["gen"] = list(out.outputs[0].token_ids)
                    st["finish"] = out.outputs[0].finish_reason
                    st["record"] = make_record(st, stem)
                    done[out.request_id] = st
                    pending.pop(out.request_id, None)
                    continue
                if (not args.no_degeneration_stop
                        and st["n_gen"] - st["last_check"] >= args.check_every):
                    st["last_check"] = st["n_gen"]
                    st["gen"] = list(out.outputs[0].token_ids)
                    d = degeneration.check(st["gen"])
                    if d:
                        st["degen"] = d
                        #: a LIST (vLLM V1: abort_request(request_ids: list[str])); a bare string aborted nothing
                        eng.abort_request([out.request_id])
                        st["finish"] = "degeneration"
                        st["record"] = make_record(st, stem)
                        done[out.request_id] = st
                        pending.pop(out.request_id, None)
        done.update(pending)
        wave_seconds = round(time.time() - t_wave, 1)

        records, scored = [], []
        for rid, st in done.items():
            rec = st.get("record") or make_record(st, stem)
            records.append(rec)
            # `hit_cap` marks a censored generation for the scorer. Under P18 the
            # only cap is the real context, so it is set from that, never from a
            # chosen token budget.
            scored.append(score_sample(st["sample"], rec["raw"], hit_cap=rec["context_limit_reached"]))

        records.sort(key=lambda r: r["id"])
        n = len(records)
        in_tok = sum(r["prompt_tokens"] for r in records)
        out_tok = sum(r["generated_tokens"] for r in records)
        lens = sorted(r["generated_tokens"] for r in records)
        summary = {
            "label": args.label, "model": args.model, "prompts": prompts_path,
            "n_samples": n,
            # "unrestricted within the model's effective context" — the allowance
            # is not a chosen token budget, but it is NOT the architectural 262K.
            "unrestricted_within_effective_context": True,
            "censored_measurement": False,
            "context_len": ctx, "context_resolution": ctx_info,
            "stop_ids": stop_ids,
            "system_message": args.system if args.protocol == "project" else None,
            "protocol": args.protocol,
            "chat_template_kwargs": template_kwargs,
            "model_revision": args.revision,
            "tokenizer_source": args.tokenizer or args.model,
            # The *rule*, not the path: the path names the checkpoint being
            # evaluated, which differs between every arm by construction and is
            # therefore unusable as a shared protocol identity.
            "tokenizer_source_rule": (
                TOKENIZER_SOURCE_CHECKPOINT if not args.tokenizer
                else f"external: {args.tokenizer}"),
            "tokenizer_sha256": tokenizer_files_sha256(args.tokenizer or args.model),
            "identity": identity,
            "chat_template_sha256": hashlib.sha256(
                (tok.chat_template or "").encode()).hexdigest(),
            "thinking_mode": template_kwargs.get(
                "enable_thinking",
                "template-default (not overridden)"),
            # The sampling parameters actually passed to SamplingParams. Recorded
            # rather than assumed: they are material to whether two rollouts are
            # comparable, and a reader reconstructing the generation protocol from
            # this summary must not have to infer them from the source. Purely
            # additive -- nothing about generation changes.
            "sampling": {**sampling_used,
                         "max_tokens_rule": MAX_TOKENS_RULE,
                         "degeneration_check_every": args.check_every},
            **({"decoding_protocol": DEC.identity(protocol)} if protocol else {}),
            "libraries": library_versions(),
            "degeneration_stop": not args.no_degeneration_stop,
            "wave_seconds": wave_seconds,
            "throughput": {
                "input_tokens": in_tok, "output_tokens": out_tok,
                "output_tokens_p50": lens[n // 2],
                "output_tokens_p95": lens[min(n - 1, int(n * 0.95))],
                "output_tokens_max": lens[-1],
                "generation_wall_seconds": wave_seconds,
                "output_tokens_per_second": round(out_tok / wave_seconds, 1)
                if wave_seconds else None,
                "prompts_per_second": round(n / wave_seconds, 4)
                if wave_seconds else None,
                "scheduler_steps": steps,
                "seconds_per_step": round(wave_seconds / steps, 4) if steps else None,
                # Median, not just the mean: a few long prefill steps skew the
                # mean, and the gate is written against the median.
                "step_seconds_p50": round(_pct(step_s, 0.50), 5) if step_s else None,
                "step_seconds_p95": round(_pct(step_s, 0.95), 5) if step_s else None,
                "step_ms_p50": round(_pct(step_s, 0.50) * 1000, 2) if step_s else None,
                "concurrency_start": conc[0] if conc else 0,
                "concurrency_max": max(conc) if conc else 0,
                "effective_batch_size_mean": round(sum(conc) / len(conc), 2)
                if conc else None,
                "submission": ("all requests added to the engine before the first "
                               "step; vLLM schedules them with continuous "
                               "batching — not a serial loop"),
            },
            "engine": {**engine_settings, "init_seconds": init_seconds,
                       "init_amortised_over_sets": len(args.prompts)},
            "stop_reasons": {r: sum(1 for x in records if x["stop_reason"] == r)
                             for r in sorted({x["stop_reason"] for x in records})},
            "natural_termination_rate": round(
                sum(x["natural_termination"] for x in records) / n, 4),
            "degeneration_rate": round(
                sum(x["stop_reason"] == "degeneration" for x in records) / n, 4),
            "degeneration_kinds": {k: sum(1 for x in records
                                          if x.get("degeneration_kind") == k)
                                   for k in ("cycle", "low_novelty", "rambling")},
            "context_limit_rate": round(
                sum(x["context_limit_reached"] for x in records) / n, 4),
            "right_censored_rate": round(
                sum(x["right_censored"] for x in records) / n, 4),
            "generated_tokens_p50": lens[n // 2],
            "generated_tokens_mean": round(out_tok / n, 1),
            "behavior": behavior_score(scored),
            "aggregate": aggregate(scored),
        }
        if args.diagnostics:
            summary["gpu"] = {"final": gpu_sample(), "during_wave": gpu_samples}
            utils = [int(g["utilization.gpu"]) for g in gpu_samples
                     if str(g.get("utilization.gpu", "")).isdigit()]
            if utils:
                summary["gpu"]["utilization_p50"] = _pct(sorted(utils), 0.50)
                summary["gpu"]["utilization_min"] = min(utils)
                summary["gpu"]["samples"] = len(utils)
        out = (Path(args.out) if args.out
               else Path(args.out_dir) / f"{Path(prompts_path).stem}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        #: the generations first, then the summary, each written whole and renamed into place: a reader that sees a
        #: unit's summary sees all of its generations (the summary is the unit's completion marker)
        write_atomic(out.with_suffix(".generations.jsonl"),
                     "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        write_atomic(out, json.dumps(summary, indent=1, ensure_ascii=False))
        results.append(summary)
        t = summary["throughput"]
        print(f"[{args.label}] {Path(prompts_path).stem}: {n} prompts, "
              f"{out_tok:,} out-tok in {wave_seconds}s = "
              f"{t['output_tokens_per_second']} tok/s, "
              f"{t['prompts_per_second']} prompts/s, "
              f"eff.batch {t['effective_batch_size_mean']}, "
              f"{t['seconds_per_step']}s/step", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
