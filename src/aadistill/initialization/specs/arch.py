"""Architecture description and the adapter boundary.

The AutoInitializer searches over *structural transformations*. Which structural
fields exist, what they are called, where the blocks live and which linear reads
the residual stream are **family knowledge**, and family knowledge lives here —
never in the search engine and never in an operator's control flow.

Three things are separated on purpose:

``ArchSpec``
    A hashable, family-tagged bag of structural fields. It is deliberately not a
    fixed dataclass of ``hidden_size``/``num_hidden_layers``/...: a future MoE or
    MLA family declares field names this module has never heard of, and the
    engine still has to compare, diff and hash specs. Comparison is therefore
    field-name based, and an adapter owns the names.

``Capability``
    What a family *can do*, as opaque strings. An operator declares the
    capabilities it needs; the registry dispatches on that instead of on
    ``isinstance`` or on a family name. This is what lets a new attention family
    arrive with its own ``ATTENTION`` implementation and no core edit.

``ArchitectureAdapter``
    The only object allowed to know that a Qwen3 block keeps its FFN under
    ``.mlp`` and its input norm under ``.input_layernorm``. Methods that only make
    sense under a capability raise ``UnsupportedCapability`` by default, so a
    partial adapter is a loud failure rather than a silent one.

Nothing here imports an operator, the search engine, or a model family. The
dependency arrow points one way: engine -> operators -> adapters -> this module.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


class UnsupportedCapability(NotImplementedError):
    """An adapter was asked for something its declared capabilities exclude."""


class Capability:
    """Opaque capability tags.

    Strings rather than an enum: a family defined outside this repository must be
    able to declare a capability the core has never seen, and an enum would force
    a core edit to do it. The constants below are the ones v1 dispatches on; they
    are a convenience, not a closed set.
    """

    RESIDUAL_STREAM = "residual_stream"
    PRENORM_BLOCKS = "prenorm_blocks"
    BLOCK_LIST = "block_list"
    DENSE_FFN = "dense_ffn"
    MOE_FFN = "moe_ffn"
    MOE_ROUTER = "moe_router"
    MOE_SHARED_EXPERT = "moe_shared_expert"
    ATTENTION_MHA = "attention.mha"
    ATTENTION_GQA = "attention.gqa"
    ATTENTION_MLA = "attention.mla"
    ATTENTION_LINEAR = "attention.linear"
    TIED_EMBEDDINGS = "tied_embeddings"
    RMS_NORM = "rms_norm"
    ACTIVATION_STATS = "activation_stats"
    LOGIT_COMPARABLE = "logit_comparable"
    #: The model factors as ``logits = head(final_hidden_states(ids))``, so a
    #: caller can run the backbone over a whole sequence and project only the
    #: rows it will score. See ``ArchitectureAdapter.final_hidden_states``.
    OUTPUT_HEAD = "output_head"
    #: The output head is ``post(h @ W.T + b)`` with an elementwise ``post``
    #: (a logit scale, a final soft-cap), so the logit of ANY chosen entry is a
    #: function of the final hidden state and that entry's head row alone. See
    #: ``ArchitectureAdapter.linear_output_head``.
    OUTPUT_HEAD_LINEAR = "output_head.linear"


@dataclass(frozen=True)
class ArchSpec:
    """An immutable structural description of one model.

    ``fields`` is stored as a sorted tuple of pairs so the spec is hashable and
    its serialization is canonical — two specs built in different field orders
    hash identically, which the state store depends on.
    """

    family: str
    fields: tuple[tuple[str, Any], ...]

    @classmethod
    def of(cls, family: str, fields: Mapping[str, Any]) -> ArchSpec:
        return cls(family, tuple(sorted((str(k), v) for k, v in fields.items())))

    def as_dict(self) -> dict[str, Any]:
        return dict(self.fields)

    def __getitem__(self, key: str) -> Any:
        d = self.as_dict()
        if key not in d:
            raise KeyError(f"{self.family} spec has no structural field {key!r}; "
                           f"declared: {sorted(d)}")
        return d[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.as_dict().get(key, default)

    def replace(self, **updates: Any) -> ArchSpec:
        """A new spec with some fields changed. Unknown field names are refused.

        Adding a field would silently widen the structural description, and the
        diff machinery would then read the addition as a change no operator
        declared. New fields belong to a new adapter version.
        """
        known = self.as_dict()
        unknown = sorted(set(updates) - set(known))
        if unknown:
            raise KeyError(
                f"{self.family} spec has no structural fields {unknown}; a "
                "transformation that introduces a field needs an adapter version "
                "that declares it")
        return ArchSpec.of(self.family, {**known, **updates})

    def diff(self, other: ArchSpec) -> frozenset[str]:
        """Structural field names whose values differ (family mismatch included)."""
        if self.family != other.family:
            raise ValueError(
                f"cannot diff a {self.family} spec against a {other.family} spec")
        a, b = self.as_dict(), other.as_dict()
        keys = set(a) | set(b)
        return frozenset(k for k in keys if a.get(k, _MISSING) != b.get(k, _MISSING))

    def matches(self, other: ArchSpec) -> bool:
        return self.family == other.family and self.fields == other.fields

    @property
    def spec_hash(self) -> str:
        return hashlib.sha256(
            json.dumps({"family": self.family, "fields": self.as_dict()},
                       sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()

    def describe(self) -> str:
        inner = ", ".join(f"{k}={v}" for k, v in self.fields)
        return f"{self.family}({inner})"


_MISSING = object()


class ArchitectureAdapter(ABC):
    """Everything the engine and the operators are allowed to know about a family.

    Subclasses implement only what their ``capabilities`` promise. The default
    bodies raise ``UnsupportedCapability`` so that an operator which skipped its
    capability check fails at the boundary instead of reaching into a module tree
    that does not have the shape it assumed.
    """

    family: str = ""
    adapter_version: str = ""
    capabilities: frozenset[str] = frozenset()
    #: The structural field names this adapter manages. An operator may only
    #: declare `modifies`/`preserves` over these.
    structural_fields: tuple[str, ...] = ()

    # --- spec algebra ------------------------------------------------------

    @abstractmethod
    def spec_from_config(self, config: Any) -> ArchSpec:
        """Read a model config into a family-tagged structural spec."""

    @abstractmethod
    def build_config(self, base_config: Any, spec: ArchSpec) -> Any:
        """A config at ``spec``, inheriting non-structural settings from ``base``."""

    @abstractmethod
    def param_count(self, spec: ArchSpec) -> int:
        """Exact parameter count implied by a spec, without building the model."""

    @abstractmethod
    def validate_target(self, spec: ArchSpec) -> None:
        """Raise if ``spec`` is not a coherent target for this family."""

    def spec_of(self, model: Any) -> ArchSpec:
        return self.spec_from_config(model.config)

    # --- model lifecycle ---------------------------------------------------

    @abstractmethod
    def build_model(self, config: Any, dtype: Any, seed: int) -> Any:
        """A fresh model at ``config``; deterministic given ``seed``."""

    @abstractmethod
    def save(self, model: Any, path: str, *, max_shard_size: str | int | None = None) -> None:
        """Write a checkpoint. ``max_shard_size`` is honoured when the format shards."""

    @abstractmethod
    def load(self, path: str, dtype: Any = None, device: str = "cpu") -> Any:
        """Canonical reload. The engine hashes and measures whatever this returns."""

    @abstractmethod
    def weight_files(self, path: str) -> list[str]:
        """Every weight shard in the directory, as filenames relative to it.

        A list rather than a single name because a 30B-class teacher is always
        sharded and a depth-only 4B intermediate already can be. The caller sorts;
        the adapter only has to find them.
        """

    def index_file(self, path: str) -> str | None:
        """The shard index filename, when the format uses one."""
        return None

    # --- structure accessors ----------------------------------------------

    def blocks(self, model: Any) -> list[Any]:
        raise UnsupportedCapability(
            f"{self.family} adapter does not expose a block list")

    def set_blocks(self, model: Any, blocks: Iterable[Any], *,
                   update_config: bool = True) -> None:
        """Replace the block list.

        `update_config=False` swaps the blocks and leaves
        `config.num_hidden_layers` alone. Temporary bypassing needs that:
        rewriting the layer count would change what the config hash and any
        downstream mask construction describe, for a change that is meant to
        last only as long as a `with` block.
        """
        raise UnsupportedCapability(
            f"{self.family} adapter does not expose a block list")

    def attention(self, block: Any) -> Any:
        raise UnsupportedCapability(f"{self.family} adapter has no attention accessor")

    def ffn(self, block: Any) -> Any:
        raise UnsupportedCapability(f"{self.family} adapter has no FFN accessor")

    def stream_in_projections(self, block: Any) -> dict[str, tuple[Any, Any]]:
        """Linears that *read* the residual stream: role -> (linear, preceding norm).

        The norm is part of the answer because a width transformation folds the
        preceding elementwise norm weight into the linear (``W diag(w) P``) and
        then sets that norm to ones. Which norm precedes which projection is
        family knowledge; pairing them here keeps the operator from guessing.
        """
        raise UnsupportedCapability(f"{self.family} adapter has no stream readers")

    def stream_out_projections(self, block: Any) -> dict[str, Any]:
        """Linears that *write* the residual stream, by role name."""
        raise UnsupportedCapability(f"{self.family} adapter has no stream writers")

    def residual_writes(self, block: Any) -> dict[str, Any]:
        """The modules whose OUTPUT tensor the block adds, unchanged, into the residual stream, by point:
        ``"attention"`` (the attention sublayer's output) and ``"ffn"`` (the FFN sublayer's output).

        Stricter than `stream_out_projections`: a family that scales, norms or gates a projection's output before
        its residual add (a post-sublayer norm, a layer scale) does not satisfy it with that projection and must
        name the module whose output is what is added, or not implement this. Read by module-output distillation
        (`aadistill.training.module_output`), which hooks these modules' outputs. Added 2026-12-26; it is not a
        capability tag, so no family's `identity()` changes."""
        raise UnsupportedCapability(f"{self.family} adapter names no residual writes")

    def attn_norm(self, block: Any) -> Any:
        raise UnsupportedCapability(f"{self.family} adapter has no attention norm")

    def attention_subnorms(self, block: Any) -> dict[str, Any]:
        """Per-head norms INSIDE attention, by role. Empty when a family has none.

        Qwen3 normalizes q and k before RoPE; a family without them returns {}.
        They are copied across a width change rather than transformed, because
        they act on the head dimension, which width compression does not touch.
        """
        return {}

    def ffn_norm(self, block: Any) -> Any:
        raise UnsupportedCapability(f"{self.family} adapter has no FFN norm")

    def embedding(self, model: Any) -> Any:
        raise UnsupportedCapability(f"{self.family} adapter has no embedding accessor")

    def final_norm(self, model: Any) -> Any:
        raise UnsupportedCapability(f"{self.family} adapter has no final norm accessor")

    def final_hidden_states(self, model: Any, input_ids: Any,
                            attention_mask: Any = None, *, position_ids: Any = None,
                            past_key_values: Any = None) -> Any:
        """``[B, T, H]``: exactly what the model's output head reads.

        ``position_ids`` (optional, ``[B, T]``) are passed to the model as given; ``None`` keeps the model's own
        default (positions ``0 .. T-1``). ``past_key_values`` (optional) is an external key/value store every
        attention layer calls as ``update(key, value, layer_idx) -> (keys, values)`` (the HF cache protocol): the
        layer attends over what it returns. With a store, ``attention_mask`` is the prepared 4D mask (or ``None``
        for the attention's own causal path when the store adds nothing before the queries) and is applied as given,
        never re-derived from the store. A caller that continues a sequence after a recorded prefix (a response
        branched from a packed row) supplies the positions, the store and the offset causal mask.

        Everything the family applies between the last block and the output
        projection -- the final norm, any scaling -- is applied here, so that
        ``output_logits(model, final_hidden_states(model, ids))`` equals the
        model's own logits position for position. A family whose logits are not
        a row-wise function of these states must not declare
        ``Capability.OUTPUT_HEAD``.
        """
        raise UnsupportedCapability(
            f"{self.family} adapter does not factor its output head")

    def output_logits(self, model: Any, hidden: Any) -> Any:
        """The output head on hidden rows of any leading shape: ``[..., H] -> [..., V]``.

        Row-wise by contract: projecting a subset of rows yields those rows of
        the full projection. Any family-specific post-processing of logits
        (softcapping, a logit scale) belongs here, not in a caller.
        """
        raise UnsupportedCapability(
            f"{self.family} adapter does not factor its output head")

    def linear_output_head(self, model: Any) -> Any:
        """The output head as a
        :class:`~aadistill.initialization.scoring.output_head.LinearOutputHead`.

        Requires ``Capability.OUTPUT_HEAD_LINEAR``: the family's logits are an
        affine map of ``final_hidden_states`` followed by an elementwise
        post-process, and this returns that map's parameters (weight, bias,
        logit scale, final soft-cap, tying). A family whose head is anything
        else -- an adaptive softmax, a mixture of heads -- must not declare it.
        """
        raise UnsupportedCapability(
            f"{self.family} adapter does not describe its output head as a "
            "linear map")

    def head_groups(self, spec: ArchSpec) -> tuple[int, int, int]:
        """(query heads, key/value heads, head dim) for grouped attention."""
        raise UnsupportedCapability(f"{self.family} adapter is not a grouped-attention family")

    def stats_collector(self, model: Any) -> Any:
        """A streaming activation-statistics collector for this family."""
        raise UnsupportedCapability(
            f"{self.family} adapter cannot collect activation statistics")

    # --- helpers -----------------------------------------------------------

    def requires(self, *capabilities: str) -> None:
        missing = sorted(set(capabilities) - set(self.capabilities))
        if missing:
            raise UnsupportedCapability(
                f"{self.family} adapter lacks capabilities {missing}")

    def identity(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "adapter_version": self.adapter_version,
            "capabilities": sorted(self.capabilities),
            "structural_fields": list(self.structural_fields),
        }


# --- adapter registry ------------------------------------------------------
#
# An explicit, instantiable registry. It used to be a module-level dict that the
# concrete adapter populated at import time, which meant `get_adapter("qwen3")`
# resolved only if something, somewhere, had already imported that module. Under
# randomized test ordering whole files failed at collection in one run and
# passed in the next, and the failure mode on a pod would have been worse: a
# driver resolving an adapter because of an unrelated import three modules away.
#
# Registration is now something a caller DOES, not something importing causes.


class AdapterRegistry:
    """Families that have been explicitly registered. Owns no import side effects."""

    def __init__(self) -> None:
        self._adapters: dict[str, ArchitectureAdapter] = {}

    def register(self, adapter: ArchitectureAdapter, *,
                 replace: bool = False) -> ArchitectureAdapter:
        """Register under the adapter's family name.

        Idempotent for the same family at the same version, so several entry
        points may bootstrap in one process. Re-registering a family at a
        DIFFERENT version is refused unless `replace` is passed: a search
        manifest records the adapter version it ran under, and a silent swap
        would invalidate that record.
        """
        if not adapter.family:
            raise ValueError("adapter must declare a family")
        if not adapter.adapter_version:
            raise ValueError(
                f"{adapter.family} adapter must declare an adapter_version")
        existing = self._adapters.get(adapter.family)
        if existing is not None and not replace:
            if existing.adapter_version != adapter.adapter_version:
                raise ValueError(
                    f"family {adapter.family!r} is already registered at version "
                    f"{existing.adapter_version!r}; registering "
                    f"{adapter.adapter_version!r} would change what an existing "
                    "manifest describes")
            return existing
        self._adapters[adapter.family] = adapter
        return adapter

    def get(self, family: str) -> ArchitectureAdapter:
        if family not in self._adapters:
            raise KeyError(
                f"no architecture adapter registered for family {family!r}; "
                f"registered: {sorted(self._adapters)}. Registration is "
                "explicit: call "
                "aadistill.initialization.adapters.register_builtin_adapters() "
                "(or build your own AdapterRegistry) before resolving one.")
        return self._adapters[family]

    def for_config(self, config: Any) -> ArchitectureAdapter:
        family = getattr(config, "model_type", None)
        if family is None:
            raise ValueError("config has no model_type; cannot select an adapter")
        return self.get(family)

    def families(self) -> list[str]:
        return sorted(self._adapters)

    def drop(self, family: str) -> None:
        """Test-only: forget a family so a fixture adapter cannot leak."""
        self._adapters.pop(family, None)


#: The registry an application shares across its own modules. Empty until a
#: caller fills it; nothing here populates it as a side effect of import.
DEFAULT_REGISTRY = AdapterRegistry()


def register_adapter(adapter: ArchitectureAdapter, *,
                     replace: bool = False) -> ArchitectureAdapter:
    """Register into `DEFAULT_REGISTRY`. Prefer an explicit registry."""
    return DEFAULT_REGISTRY.register(adapter, replace=replace)


def get_adapter(family: str) -> ArchitectureAdapter:
    """Resolve from `DEFAULT_REGISTRY`, which a caller must have filled."""
    return DEFAULT_REGISTRY.get(family)


def adapter_for_config(config: Any) -> ArchitectureAdapter:
    return DEFAULT_REGISTRY.for_config(config)


def registered_families() -> list[str]:
    return DEFAULT_REGISTRY.families()


def unregister_adapter(family: str) -> None:
    """Test-only: drop a family so a fixture adapter cannot leak between tests."""
    DEFAULT_REGISTRY.drop(family)
