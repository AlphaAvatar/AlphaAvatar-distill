#!/usr/bin/env python3
"""P1's analysis ($0, dev box): the registered comparisons of the gradient estimate with the real single-block
deletions, from a session's secured unit records. Written and committed BEFORE the measurement; every rule here is
the design's (`configs/stages/stage-1/depth_reasoning_importance/design.json :: metric, comparisons, taylor_check`).

    PYTHONPATH=src:scripts .venv/bin/python scripts/stages/stage-1/depth_reasoning_importance/analysis.py \\
        --units <dir of records/units/*.json> [--out logs/stages/stage-1/depth_reasoning_importance/results/p1.json]

Aggregation: a problem's value is the mean of its two orders; a type's the mean over its problems; the primary value
the unweighted mean over the four types. Removal candidates: signed I_grad ascending, ties to the lower block.
Bootstrap: problems resampled with replacement within each type, the gradient and the deletion from the same
resample, B and the seed from the design.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

DESIGN = REPO / "configs/stages/stage-1/depth_reasoning_importance/design.json"
HIST_KL = REPO / ("logs/stages/stage-1/single_operator_budget/runs/sob1_phase1_20261119_194259/evidence/depth_only/"
                  "records/build.json")
SETS = ("measurement", "validation")


# ---- statistics -----------------------------------------------------------------------------------------------------

def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties sharing their mean rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b) -> float:
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else float("nan")


def kendall_tau_b(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    conc = disc = ta = tb = 0
    for i in range(n):
        da, db = np.sign(a[i] - a[i + 1:]), np.sign(b[i] - b[i + 1:])
        prod = da * db
        conc += int((prod > 0).sum())
        disc += int((prod < 0).sum())
        ta += int(((da == 0) & (db != 0)).sum())
        tb += int(((db == 0) & (da != 0)).sum())
    den = np.sqrt((conc + disc + ta) * (conc + disc + tb))
    return float((conc - disc) / den) if den else float("nan")


def order_ascending(x) -> list[int]:
    """Block indices by value ascending, ties to the lower index."""
    return sorted(range(len(x)), key=lambda i: (float(x[i]), i))


def top_k(grad, actual, k: int) -> dict:
    cand = order_ascending(grad)[:k]
    best = order_ascending(actual)[0]
    truly = set(order_ascending(actual)[:k])
    g_rank = order_ascending(grad).index(best) + 1
    return {"K": k, "candidates": cand, "holds_least_damaging": best in cand, "least_damaging": best,
            "gradient_rank_of_least_damaging": g_rank, "overlap_with_true_bottom_k": len(truly & set(cand)),
            "regret": float(min(actual[i] for i in cand) - min(actual))}


def agreement(grad, actual, ks=(4, 6, 8)) -> dict:
    grad, actual = np.asarray(grad, float), np.asarray(actual, float)
    return {"spearman": spearman(grad, actual), "kendall_tau_b": kendall_tau_b(grad, actual),
            "sign_agreement": float(np.mean(np.sign(grad) == np.sign(actual))),
            "top_k": {str(k): top_k(grad, actual, k) for k in ks}}


# ---- loading ----------------------------------------------------------------------------------------------------------

def load(units: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(Path(units).glob("*.json")):
        r = json.loads(p.read_text())
        out[r["unit"]] = r
    return out


def data() -> tuple[dict, dict, dict]:
    d = json.loads(Path(DESIGN).read_text())
    dd = REPO / d["data"]["dir"]
    items = {json.loads(x)["item_id"]: json.loads(x) for x in (dd / "items.jsonl").open()}
    problems = {json.loads(x)["problem_id"]: json.loads(x) for x in (dd / "problems.jsonl").open()}
    return d, items, problems


class Table:
    """Item-level arrays of one set, and the problem / type / primary aggregation the design registers."""

    def __init__(self, split: str, items: dict, problems: dict, recs: dict, n_blocks: int):
        self.split = split
        self.pids = sorted(p for p, x in problems.items() if x["split"] == split)
        self.dims = sorted({problems[p]["dimension"] for p in self.pids})
        self.dim_of = np.array([self.dims.index(problems[p]["dimension"]) for p in self.pids])
        self.orders = ("A", "B")
        t = recs["teacher"]["items"]
        g = recs[f"grad__{split}"]["items"]
        self.n = n_blocks

        def arr(f):
            return np.array([[f(f"{p}|{o}") for o in self.orders] for p in self.pids], dtype=float)
        self.m_t = arr(lambda i: t[i]["margin"])                                     #: [P, 2]
        self.pab = arr(lambda i: t[i]["p_ab"])
        self.top1_label = arr(lambda i: float(t[i]["top1"] in (items[i]["positive_token_id"],
                                                               items[i]["negative_token_id"])))
        self.grad = np.array([[g[f"{p}|{o}"]["importance"] for o in self.orders] for p in self.pids])  # [P, 2, L]
        self.m_del = np.full((len(self.pids), 2, n_blocks), np.nan)
        self.kl = np.full((len(self.pids), 2, n_blocks), np.nan)
        for b in range(n_blocks):
            r = recs.get(f"delete__{b:02d}")
            if r is None:
                continue
            for pi, p in enumerate(self.pids):
                for oi, o in enumerate(self.orders):
                    x = r["items"][f"{p}|{o}"]
                    self.m_del[pi, oi, b] = x["margin"]
                    self.kl[pi, oi, b] = x["kl_teacher"]
        self.actual = self.m_t[:, :, None] - self.m_del                               #: [P, 2, L]
        self.pass_of = np.array([[items[f"{p}|{o}"]["pass"] for o in self.orders] for p in self.pids])

    def primary(self, per_item: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """[P, 2, L] (or [P, 2]) -> the primary aggregate over the problems ``idx`` (default all)."""
        idx = np.arange(len(self.pids)) if idx is None else idx
        grp = per_item[idx].mean(axis=1)
        dims = self.dim_of[idx]
        return np.mean([grp[dims == k].mean(axis=0) for k in range(len(self.dims))], axis=0)

    def by_dim(self, per_item: np.ndarray) -> dict[str, np.ndarray]:
        grp = per_item.mean(axis=1)
        return {d: grp[self.dim_of == k].mean(axis=0) for k, d in enumerate(self.dims)}

    def one_order(self, per_item: np.ndarray, which: int) -> np.ndarray:
        """The primary aggregate from one pass only (each problem's order read in that pass)."""
        sel = np.where(self.pass_of == which)
        vals = np.zeros((len(self.pids),) + per_item.shape[2:])
        vals[sel[0]] = per_item[sel[0], sel[1]]
        return np.mean([vals[self.dim_of == k].mean(axis=0) for k in range(len(self.dims))], axis=0)


def bootstrap(tab: Table, b: int, seed: int, ks=(4, 6, 8), subset: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    base = np.arange(len(tab.pids)) if subset is None else subset
    by_dim = [base[tab.dim_of[base] == k] for k in range(len(tab.dims))]
    rho, tau, sign = [], [], []
    hold = {k: [] for k in ks}
    regret = {k: [] for k in ks}
    for _ in range(b):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_dim])
        g, a = tab.primary(tab.grad, idx), tab.primary(tab.actual, idx)
        rho.append(spearman(g, a))
        tau.append(kendall_tau_b(g, a))
        sign.append(float(np.mean(np.sign(g) == np.sign(a))))
        for k in ks:
            t = top_k(g, a, k)
            hold[k].append(t["holds_least_damaging"])
            regret[k].append(t["regret"])

    def ci(x):
        x = np.asarray(x, float)
        return {"low": float(np.percentile(x, 2.5)), "high": float(np.percentile(x, 97.5)), "mean": float(x.mean())}
    return {"B": b, "seed": seed, "spearman": ci(rho), "kendall_tau_b": ci(tau), "sign_agreement": ci(sign),
            "top_k": {str(k): {"holds_least_damaging_rate": float(np.mean(hold[k])), "regret": ci(regret[k])}
                      for k in ks}}


# ---- the analysis -----------------------------------------------------------------------------------------------------

def teacher_behaviour(tab: Table) -> dict:
    out = {}
    for k, d in enumerate(tab.dims + ["all"]):
        sel = tab.dim_of == k if d != "all" else np.ones(len(tab.pids), bool)
        m = tab.m_t[sel]
        out[d] = {"problems": int(sel.sum()), "prompt_accuracy": float(np.mean(m > 0)),
                  "group_accuracy_both_orders": float(np.mean((m > 0).all(axis=1))),
                  "accuracy_correct_at_A": float(np.mean(m[:, 0] > 0)),
                  "accuracy_correct_at_B": float(np.mean(m[:, 1] > 0)),
                  "margin_quantiles": {q: float(np.quantile(m, q / 100)) for q in (5, 25, 50, 75, 95)},
                  "margin_mean": float(m.mean()), "negative_margin_share": float(np.mean(m < 0)),
                  "p_ab_mean": float(tab.pab[sel].mean()), "top1_is_a_label_rate": float(tab.top1_label[sel].mean())}
    return out


def geometry(recs: dict, split: str, n: int) -> dict:
    geo = recs["teacher"]["geometry_by_row"]
    out = {}
    for where in ("all", "decision"):
        cos = np.zeros(n)
        un = np.zeros(n)
        inn = np.zeros(n)
        cnt = np.zeros(n)
        for key, g in geo.items():
            if not key.startswith(split + "|"):
                continue
            x = g[where]
            cos += np.array(x["cos_sum"])
            un += np.array(x["update_norm_sum"])
            inn += np.array(x["input_norm_sum"])
            cnt += np.array(x["positions"])
        out[where] = {"block_influence": (1 - cos / cnt).tolist(), "update_norm_ratio": (un / inn).tolist(),
                      "positions": int(cnt[0])}
    return out


def historical_depth_kl(n: int) -> list[float] | None:
    if not HIST_KL.is_file():
        return None
    b = json.loads(HIST_KL.read_text())
    r0 = next(r for r in b["depth"]["search_rounds"] if r["round"] == 0)
    if r0["removed_before"]:
        raise SystemExit("the historical round 0 is not the single-block round")
    s = {int(x["candidate"]): float(x["score"]) for x in r0["table"]}
    return [s[i] for i in range(n)] if len(s) == n else None


def comparisons(tab: Table, recs: dict, actual: np.ndarray, grad: np.ndarray, n: int, ks=(4, 6, 8)) -> dict:
    geo = geometry(recs, tab.split, n)
    metrics = {"block_influence": np.array(geo["all"]["block_influence"]),
               "update_norm_ratio": np.array(geo["all"]["update_norm_ratio"]),
               "decision_kl": tab.primary(tab.kl)}
    hist = historical_depth_kl(n)
    if hist is not None:
        metrics["historical_depth_kl_calib_base_v2"] = np.array(hist)
    out = {"geometry": geo}
    for name, x in metrics.items():
        out[name] = {"values": x.tolist(),
                     "vs_actual": agreement(x, actual, ks),
                     "vs_gradient": {"spearman": spearman(x, grad), "kendall_tau_b": kendall_tau_b(x, grad)}}
    return out


def taylor(tab: Table, recs: dict, d: dict, n: int) -> dict:
    """Primary margin change of each scaled update against eps * I_grad (measurement set)."""
    if tab.split != "measurement":
        return {}
    out = {}
    g = tab.primary(tab.grad)
    for eps in d["taylor_check"]["eps"]:
        dm = np.full(n, np.nan)
        for b in range(n):
            r = recs.get(f"scale__{b:02d}__{eps}")
            if r is None:
                continue
            ms = np.array([[r["items"][f"{p}|{o}"]["margin"] for o in tab.orders] for p in tab.pids])
            dm[b] = tab.primary(tab.m_t - ms)
        ok = ~np.isnan(dm)
        out[str(eps)] = {"delta_margin": dm.tolist(), "predicted": (eps * g).tolist(),
                         "ratio_actual_over_predicted": (dm / (eps * g)).tolist(),
                         "spearman_vs_gradient": spearman(dm[ok], g[ok]) if ok.sum() > 2 else None,
                         "spearman_vs_deletion": spearman(dm[ok], tab.primary(tab.actual)[ok]) if ok.sum() > 2 else None}
    a = tab.primary(tab.actual)
    out["1.0"] = {"delta_margin": a.tolist(), "predicted": g.tolist(), "ratio_actual_over_predicted": (a / g).tolist(),
                  "spearman_vs_gradient": spearman(a, g)}
    return out


def analyse_set(tab: Table, recs: dict, d: dict, n: int) -> dict:
    ks = tuple(d["metric"]["candidate_sets"]["K"])
    bcfg = d["metric"]
    g, a = tab.primary(tab.grad), tab.primary(tab.actual)
    corr_sub = np.where((tab.m_t > 0).all(axis=1))[0]
    res = {"problems": len(tab.pids), "types": tab.dims, "teacher": teacher_behaviour(tab),
           "per_block": {"gradient": g.tolist(), "actual": a.tolist(),
                         "gradient_by_type": {k: v.tolist() for k, v in tab.by_dim(tab.grad).items()},
                         "actual_by_type": {k: v.tolist() for k, v in tab.by_dim(tab.actual).items()},
                         "decision_kl": tab.primary(tab.kl).tolist(),
                         "accuracy_after_deletion": [float(np.mean(tab.m_del[:, :, b] > 0)) for b in range(n)],
                         "group_accuracy_after_deletion": [float(np.mean((tab.m_del[:, :, b] > 0).all(axis=1)))
                                                           for b in range(n)],
                         "gradient_rank": [order_ascending(g).index(b) + 1 for b in range(n)],
                         "actual_rank": [order_ascending(a).index(b) + 1 for b in range(n)]},
           "agreement": agreement(g, a, ks),
           "bootstrap": bootstrap(tab, int(bcfg.get("bootstrap_B", 2000)), int(bcfg.get("bootstrap_seed", 20261202)),
                                  ks),
           "by_type": {k: agreement(tab.by_dim(tab.grad)[k], tab.by_dim(tab.actual)[k], ks) for k in tab.dims},
           "by_pass": {str(w): agreement(tab.one_order(tab.grad, w), tab.one_order(tab.actual, w), ks)
                       for w in (0, 1)},
           "teacher_correct_subset": {"problems": int(len(corr_sub)),
                                      "agreement": agreement(tab.primary(tab.grad, corr_sub),
                                                             tab.primary(tab.actual, corr_sub), ks)
                                      if len(corr_sub) else None},
           "comparisons": comparisons(tab, recs, a, g, n, ks),
           "taylor": taylor(tab, recs, d, n)}
    res["sign"] = {"gradient_negative_blocks": [b for b in range(n) if g[b] < 0],
                   "actual_negative_blocks": [b for b in range(n) if a[b] < 0]}
    return res


def label_context(recs: dict, items: dict, manifest: dict) -> dict:
    """Amendment 1's diagnostic: items are complete turns, so a decision sees the labels of the earlier items of its
    row. Per set: how the teacher's logit(' A') - logit(' B') moves with the share of A among those earlier labels and
    with the immediately preceding item's label."""
    t = recs["teacher"]["items"]
    out = {}
    for s in SETS:
        xs, share, prev = [], [], []
        for key, ps in manifest["materialization"]["passes"].items():
            if not key.startswith(s + "|"):
                continue
            for r, seq in enumerate(ps["rows"]):
                seen = []
                for iid, _n, final in seq:
                    if not final:
                        continue
                    it = items[iid]
                    m = t[iid]["margin"]
                    a_minus_b = m if it["correct_label"] == "A" else -m
                    if seen:
                        xs.append(a_minus_b)
                        share.append(sum(x == "A" for x in seen) / len(seen))
                        prev.append(seen[-1])
                    seen.append(it["correct_label"])
        xs, share = np.array(xs), np.array(share)
        prev_a = np.array([p == "A" for p in prev])
        out[s] = {"decisions_with_earlier_items": int(len(xs)),
                  "spearman_logit_a_minus_b_vs_share_of_a_before": spearman(xs, share),
                  "mean_logit_a_minus_b_after_an_a": float(xs[prev_a].mean()),
                  "mean_logit_a_minus_b_after_a_b": float(xs[~prev_a].mean())}
    return out


def costs(recs: dict) -> dict:
    out = {}
    for s in SETS:
        r = recs.get(f"grad__{s}")
        if r:
            rows = r["row_seconds"]
            out[f"grad__{s}"] = {"seconds": r["seconds"], "rows": len(rows),
                                 "decisions": sum(x["decisions"] for x in rows.values()),
                                 "seconds_per_decision": r["seconds"] / max(1, sum(x["decisions"] for x in rows.values())),
                                 "gpu_peak_gib": r["gpu_peak_gib"]}
    dels = [r for u, r in recs.items() if u.startswith("delete__")]
    if dels:
        out["deletion"] = {"units": len(dels), "seconds_total": sum(r["seconds"] for r in dels),
                           "seconds_per_unit_mean": float(np.mean([r["seconds"] for r in dels])),
                           "seconds_per_row_mean": float(np.mean([v for r in dels for v in r["row_seconds"].values()])),
                           "gpu_peak_gib_max": max(r["gpu_peak_gib"] or 0 for r in dels)}
    t = recs.get("teacher")
    if t:
        out["teacher"] = {"seconds": t["seconds"], "row_seconds_mean": float(np.mean(list(t["row_seconds"].values()))),
                          "gpu_peak_gib": t["gpu_peak_gib"]}
    sc = [r for u, r in recs.items() if u.startswith("scale__")]
    if sc:
        out["scale"] = {"units": len(sc), "seconds_total": sum(r["seconds"] for r in sc)}
    return out


def analyse(units: Path) -> dict:
    d, items, problems = data()
    recs = load(units)
    n = int(d["teacher"]["n_blocks"])
    missing = [f"delete__{b:02d}" for b in range(n) if f"delete__{b:02d}" not in recs]
    if missing or "teacher" not in recs or any(f"grad__{s}" not in recs for s in SETS):
        raise SystemExit(f"incomplete units: missing {missing} / teacher / grad")
    tabs = {s: Table(s, items, problems, recs, n) for s in SETS}
    out = {"schema": "aadistill.stage1.depth_reasoning_importance.results/v1", "design_sha256":
           __import__("hashlib").sha256(Path(DESIGN).read_bytes()).hexdigest(),
           "identity": recs["teacher"]["identity"], "run_id": recs["teacher"]["run_id"],
           "sets": {s: analyse_set(tabs[s], recs, d, n) for s in SETS}}
    ks = tuple(d["metric"]["candidate_sets"]["K"])
    mg, va = tabs["measurement"].primary(tabs["measurement"].grad), tabs["validation"].primary(tabs["validation"].actual)
    vg, ma = tabs["validation"].primary(tabs["validation"].grad), tabs["measurement"].primary(tabs["measurement"].actual)
    out["cross_set"] = {"measurement_gradient_vs_validation_deletion": agreement(mg, va, ks),
                        "validation_gradient_vs_measurement_deletion": agreement(vg, ma, ks),
                        "deletion_measurement_vs_validation": {"spearman": spearman(ma, va),
                                                               "kendall_tau_b": kendall_tau_b(ma, va)},
                        "gradient_measurement_vs_validation": {"spearman": spearman(mg, vg),
                                                               "kendall_tau_b": kendall_tau_b(mg, vg)}}
    manifest = json.loads((REPO / d["data"]["dir"] / "manifest.json").read_text())
    out["label_context"] = label_context(recs, items, manifest)
    out["checks"] = {u: recs[u].get("checks") for u in recs if recs[u].get("checks")}
    out["costs"] = costs(recs)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = analyse(Path(a.units))
    text = json.dumps(res, indent=1, default=float) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    m = res["sets"]["measurement"]
    print(json.dumps({"measurement": {k: m["agreement"][k] for k in ("spearman", "kendall_tau_b", "sign_agreement")},
                      "top_k": {k: {x: v[x] for x in ("holds_least_damaging", "regret")}
                                for k, v in m["agreement"]["top_k"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
