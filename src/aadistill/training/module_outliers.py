"""Persistent upper outliers among per-term supervision errors: which (position, point) terms of a module-output
objective are extreme in most calibration batches (robust calibration, 2026-12-29).

**Per batch, per point** (attention and FFN never pooled): the term errors ``e_l`` (each term's unweighted mean
relative squared error over the batch's rows, one value per supervised position ``l``) are transformed
``x_l = log1p(e_l)``; with ``m = median_l x_l`` and ``MAD = median_l |x_l - m|`` the modified z-score is
``z_l = 0.6744897501960817 (x_l - m) / MAD`` (Iglewicz & Hoaglin 1993); a term is an UPPER outlier of the batch when
``z_l > threshold``. Only the upper side is read: a term is never flagged for being small.

**Boundaries** (each a rule, recorded with the result; none depends on a model, a depth or a value):

* a non-finite or negative error is a numerical fault, refused (`OutlierInputError`), never filtered;
* fewer than ``min_samples`` terms: the batch is not testable for that point -- it flags nothing and says so;
* ``MAD = 0`` (more than half of the transformed errors equal): the scale falls back to the mean absolute deviation
  from the median, ``z_l = (x_l - m) / (1.253314 MeanAD)`` (the standard fallback; 1.253314 = sqrt(pi / 2) makes
  MeanAD consistent with the normal scale). A single extreme term among ``n`` equal ones then has
  ``z = n / 1.253314``: it is flagged whenever ``n / 1.253314 > threshold``, so with ``min_samples >= 5`` and a
  threshold of 3.5 one extreme term never escapes because the others are equal. No epsilon is added;
* ``MAD = MeanAD = 0`` (every transformed error equal): nothing is an outlier.

**Across batches**: a term flagged in at least ``min_batches`` of the batches is PERSISTENT. Every batch must carry
the same terms (refused otherwise). The retained set of a point is its terms less the persistent ones; a point left
with no retained term is refused (an upper-outlier rule cannot remove a whole point's supervision).

Generic: a term key is any hashable (a logical position); nothing here names a model, a number of positions or an
experiment, and the thresholds are the caller's (P3).
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence

RULE_ID = "persistent_upper_outliers/log1p_modified_z_v1"
MAD_CONSTANT = 0.6744897501960817       #: the standard normal's 0.75 quantile: z = this x (x - m) / MAD
MEANAD_CONSTANT = 1.2533141373155003    #: sqrt(pi / 2): MeanAD's normal-consistency factor (the MAD = 0 fallback)

__all__ = ["RULE_ID", "MAD_CONSTANT", "MEANAD_CONSTANT", "OutlierInputError", "validate_rule", "rule_identity",
           "batch_upper_outliers", "persistent_upper_outliers", "retained_mean"]


class OutlierInputError(ValueError):
    """An input the rule cannot read: a non-finite or negative error, terms that differ between batches, a rule
    without its parameters, or a point left with no retained term."""


def validate_rule(rule: Mapping) -> dict:
    """``{threshold: finite > 0, min_samples: int >= 3, min_batches: int >= 1}`` (and nothing else but ``id``)."""
    extra = sorted(set(rule) - {"id", "threshold", "min_samples", "min_batches"})
    if extra:
        raise OutlierInputError(f"the outlier rule has unknown keys {extra}")
    if rule.get("id", RULE_ID) != RULE_ID:
        raise OutlierInputError(f"the outlier rule {rule.get('id')!r} is not {RULE_ID!r}")
    t, n, b = rule.get("threshold"), rule.get("min_samples"), rule.get("min_batches")
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not (0 < t < math.inf):
        raise OutlierInputError("the outlier rule's threshold must be a finite number > 0")
    for name, v, low in (("min_samples", n, 3), ("min_batches", b, 1)):
        if not isinstance(v, int) or isinstance(v, bool) or v < low:
            raise OutlierInputError(f"the outlier rule's {name} must be an int >= {low}")
    return {"id": RULE_ID, "threshold": float(t), "min_samples": int(n), "min_batches": int(b)}


def rule_identity(rule: Mapping) -> str:
    """The sha256 of the validated rule as canonical JSON (sorted keys, no spaces)."""
    r = validate_rule(rule)
    return hashlib.sha256(json.dumps(r, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _checked(errors: Mapping) -> dict:
    if not errors:
        raise OutlierInputError("no term errors")
    bad = {k: v for k, v in errors.items()
           if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0}
    if bad:
        raise OutlierInputError(f"term errors that are not finite non-negative numbers: {dict(list(bad.items())[:4])}")
    return {k: float(v) for k, v in errors.items()}


def batch_upper_outliers(errors: Mapping, rule: Mapping) -> dict:
    """One batch, one point: the rule's reading of ``errors`` ``{term: error}`` (module docstring)."""
    r = validate_rule(rule)
    e = _checked(errors)
    keys = sorted(e)
    out = {"n": len(keys), "threshold": r["threshold"]}
    if len(keys) < r["min_samples"]:
        return {**out, "testable": False, "method": "insufficient_samples", "median": None, "mad": None,
                "meanad": None, "z": {}, "outliers": [],
                "why": f"{len(keys)} terms < min_samples {r['min_samples']}: no upper outlier is identifiable"}
    x = {k: math.log1p(e[k]) for k in keys}
    m = statistics.median(x.values())
    dev = {k: x[k] - m for k in keys}
    mad = statistics.median(abs(v) for v in dev.values())
    meanad = statistics.fmean(abs(v) for v in dev.values())
    if mad > 0:
        method, z = "mad", {k: MAD_CONSTANT * dev[k] / mad for k in keys}
    elif meanad > 0:
        method, z = "meanad_fallback", {k: dev[k] / (MEANAD_CONSTANT * meanad) for k in keys}
    else:
        method, z = "constant", {k: 0.0 for k in keys}
    return {**out, "testable": True, "method": method, "median": m, "mad": mad, "meanad": meanad, "z": z,
            "outliers": [k for k in keys if z[k] > r["threshold"]]}


def persistent_upper_outliers(batches: Sequence[Mapping], rule: Mapping) -> dict:
    """Every batch's reading (`batch_upper_outliers`), each term's count of batches that flag it, the PERSISTENT terms
    (flagged in at least ``min_batches``), and the retained terms; one point's terms per call."""
    r = validate_rule(rule)
    if not batches:
        raise OutlierInputError("no batches")
    keys = sorted(_checked(batches[0]))
    for i, b in enumerate(batches):
        if sorted(b) != keys:
            raise OutlierInputError(f"batch {i} carries other terms than batch 0")
    if r["min_batches"] > len(batches):
        raise OutlierInputError(f"min_batches {r['min_batches']} > the {len(batches)} batches")
    per = [batch_upper_outliers(b, r) for b in batches]
    counts = {k: sum(1 for p in per if k in p["outliers"]) for k in keys}
    persistent = [k for k in keys if counts[k] >= r["min_batches"]]
    retained = [k for k in keys if k not in persistent]
    if not retained:
        raise OutlierInputError("every term is a persistent outlier: no retained term")
    return {"rule": r, "rule_sha256": rule_identity(r), "batches": per, "counts": counts, "persistent": persistent,
            "retained": retained}


def retained_mean(errors: Mapping, excluded) -> float:
    """The mean of ``errors`` over the terms not in ``excluded`` (one point's re-averaged term)."""
    e = _checked(errors)
    kept = [v for k, v in e.items() if k not in set(excluded)]
    if not kept:
        raise OutlierInputError("no retained term")
    return statistics.fmean(kept)
