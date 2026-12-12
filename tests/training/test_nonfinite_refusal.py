"""Non-finite values refuse the update (`aadistill.training.train` module docstring, 2026-12-11).

Counterexamples, each written so it also RUNS against the implementation before the fix (the names added by the fix
are looked up with a fallback): there the per-token hidden-state branch skipped the target check, `finish` did not
check its loss, and the trainer clipped and stepped whatever the gradient was. Each test asserts the refusal AND what
a refusal must leave untouched: the parameters, the optimizer state, the step counter, the last checkpoint.

* the per-token error refuses a NaN target, an infinite target, a zero row energy, a row energy so small its inverse
  overflows, and a non-finite loss at `finish`;
* the trainer refuses: a non-finite CE / KD (a NaN student weight), a non-finite teacher target (a NaN teacher
  weight), a non-finite hidden-state loss, a non-finite gradient behind finite losses; each writes strict-JSON
  evidence and leaves the weights, the optimizer state and the step as they were;
* a checkpoint of non-finite state is refused and the last valid checkpoint stays the last one written;
* the gradient check is the clip's own norm: with finite values the update is bit for bit `clip_grad_norm_`'s;
* (2026-12-12, the maintainer's review of 6792129f) a refusal on a warmup step that is not the first leaves the
  optimizer's WHOLE `state_dict()` as it was, its `param_groups` (the learning rate) included: before the fix the
  step's learning rate was written into `param_groups` before any check, so a refused step still moved it; the
  refusal's evidence file is written whole (an atomic rename).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hidden_state import SCHED, cfg, student, teacher  # noqa: E402
from test_train import toy_blocks  # noqa: E402

from aadistill.training import hidden_state as HS  # noqa: E402
from aadistill.training import train as T  # noqa: E402

#: the refusal types (before the fix: whatever was raised, if anything)
REFUSAL = (getattr(T, "NonFiniteTrainingError", RuntimeError), getattr(HS, "NonFiniteHiddenState", ValueError),
           ValueError, RuntimeError)
TOKEN = HS.TOKEN


def hcfg(weight=1.0):
    return {"weight": weight, "pairs": [[p, p] for p in range(len(SCHED))], "rows": "kd", "error": TOKEN}


def trainer(tmp_path, **over):
    return T.Trainer(cfg(tmp_path, hidden=hcfg(), **over), student(), toy_blocks(), teacher=teacher(), device="cpu")


def strict(path: Path) -> dict:
    def no_constant(x):
        raise ValueError(f"bare {x} in {path}")
    return json.loads(path.read_text(), parse_constant=no_constant)


def state_of(tr) -> dict:
    return {"params": {n: p.detach().clone() for n, p in tr.student.named_parameters()},
            "opt": {id(p): {k: v.clone() for k, v in s.items() if torch.is_tensor(v)} for p, s in tr.opt.state.items()},
            "step": tr.step}


def assert_untouched(tr, before: dict, *, except_param: str | None = None) -> None:
    assert tr.step == before["step"]
    for n, p in tr.student.named_parameters():
        if n != except_param:            #: bit for bit, a NaN placed by the test equal to itself
            torch.testing.assert_close(p.detach(), before["params"][n], rtol=0, atol=0, equal_nan=True, msg=n)
    now = {id(p): {k: v for k, v in s.items() if torch.is_tensor(v)} for p, s in tr.opt.state.items()}
    assert now.keys() == before["opt"].keys()
    for k, s in now.items():
        for kk, v in s.items():
            torch.testing.assert_close(v, before["opt"][k][kk], rtol=0, atol=0, equal_nan=True)
    assert all(p.grad is None for p in tr.student.parameters())


# ---- the per-token error (`HiddenSupervision`, relative_squared_error_v1) ----------------------------------------

def _sup(t):
    return HS.HiddenSupervision(torch.tensor([0]), {0: t}, error=TOKEN)


def test_a_nan_target_is_refused():
    with pytest.raises(REFUSAL):
        _sup(torch.tensor([[float("nan"), 1.0, 0.0, 0.0]]))


def test_an_infinite_target_is_refused_not_given_weight_zero():
    """Before: ||h||^2 = inf passed the `e <= 0` check and the row's inverse energy became 0 -- silently dropped."""
    with pytest.raises(REFUSAL):
        _sup(torch.tensor([[float("inf"), 1.0, 0.0, 0.0]]))


def test_a_zero_energy_row_is_refused():
    with pytest.raises(REFUSAL):
        _sup(torch.zeros(1, 4))


def test_a_row_energy_whose_inverse_overflows_is_refused():
    """||h||^2 = 1e-40 is a positive float32 (subnormal); 1 / 1e-40 overflows float32: no arbitrary epsilon, a
    refusal."""
    t = torch.tensor([[1e-20, 0.0, 0.0, 0.0]])
    e = (t ** 2).sum(-1)
    assert bool((e > 0).all()) and not bool(torch.isfinite(1.0 / e).all())
    with pytest.raises(REFUSAL):
        _sup(t)


def test_a_non_finite_per_token_loss_is_refused_at_finish():
    sup = _sup(torch.ones(1, 4))
    sup.add(0, torch.full((1, 1, 4), float("nan")))
    with pytest.raises(REFUSAL):
        sup.finish()


# ---- the trainer --------------------------------------------------------------------------------------------------

def _first(tr, name_part: str) -> tuple[str, torch.nn.Parameter]:
    return next((n, p) for n, p in tr.student.named_parameters() if name_part in n)


def test_a_non_finite_ce_and_kd_refuse_the_update(tmp_path):
    tr = trainer(tmp_path)
    tr.step_once()                                         #: one real step: the optimizer has state to protect
    name, p = _first(tr, "layers.1.mlp.down_proj")
    with torch.no_grad():
        p[0, 0] = float("nan")
    before = state_of(tr)
    with pytest.raises(REFUSAL):
        tr.step_once()
    assert_untouched(tr, before)
    ev = sorted((Path(tr.out_dir) / "nonfinite").glob("step_*.json"))
    assert ev and strict(ev[-1])["step"] == before["step"] + 1


def test_a_non_finite_teacher_target_refuses_the_update(tmp_path):
    tr = trainer(tmp_path)
    with torch.no_grad():
        tr.teacher.model.layers[1].mlp.down_proj.weight[0, 0] = float("nan")
    before = state_of(tr)
    with pytest.raises(REFUSAL):
        tr.step_once()
    assert_untouched(tr, before)
    doc = strict(sorted((Path(tr.out_dir) / "nonfinite").glob("step_*.json"))[-1])
    assert doc["source"] == "hidden_state" and doc["layers"]


def test_a_non_finite_hidden_state_loss_refuses_the_update(tmp_path, monkeypatch):
    tr = trainer(tmp_path)
    real = HS.relative_squared_error_sum

    def overflow(hidden, rows, target, inv):
        return real(hidden, rows, target, inv) * float("inf")
    monkeypatch.setattr(HS, "relative_squared_error_sum", overflow)
    before = state_of(tr)
    with pytest.raises(REFUSAL):
        tr.step_once()
    assert_untouched(tr, before)


def test_a_non_finite_gradient_behind_finite_losses_refuses_the_update(tmp_path):
    tr = trainer(tmp_path)
    tr.step_once()
    name, p = _first(tr, "layers.0.self_attn.v_proj")
    h = p.register_hook(lambda g: g * float("inf"))
    before = state_of(tr)
    try:
        with pytest.raises(REFUSAL):
            tr.step_once()
    finally:
        h.remove()
    assert_untouched(tr, before)
    doc = strict(sorted((Path(tr.out_dir) / "nonfinite").glob("step_*.json"))[-1])
    assert doc["source"] == "gradient" and name in doc["nonfinite_parameters"]
    log = [json.loads(x) for x in (Path(tr.out_dir) / "train_log.jsonl").read_text().splitlines()]
    assert any(r["event"] == "nonfinite_refused" for r in log)


def test_a_checkpoint_of_non_finite_state_is_refused_and_the_last_one_stays(tmp_path):
    tr = trainer(tmp_path)
    tr.step_once()
    good = tr.save_checkpoint()
    latest = (Path(tr.out_dir) / "checkpoints" / "latest.txt").read_text()
    tr.step_once()
    p = next(iter(tr.opt.state))
    with torch.no_grad():
        tr.opt.state[p]["exp_avg_sq"].view(-1)[0] = float("inf")
    with pytest.raises(REFUSAL):
        tr.save_checkpoint()
    assert (Path(tr.out_dir) / "checkpoints" / "latest.txt").read_text() == latest
    assert good.is_dir() and not (Path(tr.out_dir) / "checkpoints" / f"step_{tr.step:06d}").exists()


def test_with_finite_values_the_update_is_clip_grad_norm_s_bit_for_bit(tmp_path, monkeypatch):
    """The split norm-then-clip is `clip_grad_norm_` exactly: the same steps on a twin trainer whose clip is
    `clip_grad_norm_` itself give the same weights."""
    a, b = trainer(tmp_path / "a"), trainer(tmp_path / "b")
    for _ in range(2):
        a.step_once()

    def legacy_clip(params, max_norm, total_norm, foreach=None):
        torch.nn.utils.clip_grad_norm_(params, max_norm)
    monkeypatch.setattr(torch.nn.utils, "clip_grads_with_norm_", legacy_clip)
    for _ in range(2):
        b.step_once()
    monkeypatch.undo()
    for (n, x), (_, y) in zip(a.student.named_parameters(), b.student.named_parameters()):
        assert torch.equal(x, y), n


def _state_dict_equal(a: dict, b: dict) -> None:
    assert a["param_groups"] == b["param_groups"]                   #: the learning rate, betas, eps, every key
    assert a["state"].keys() == b["state"].keys()
    for k in a["state"]:
        assert a["state"][k].keys() == b["state"][k].keys()
        for x, v in a["state"][k].items():
            w = b["state"][k][x]
            if torch.is_tensor(v):
                torch.testing.assert_close(v, w, rtol=0, atol=0, equal_nan=True)
            else:
                assert v == w


@pytest.mark.parametrize("inject", ["gradient", "hidden_state_loss"])
def test_a_refused_warmup_step_leaves_the_whole_optimizer_state_dict(tmp_path, monkeypatch, inject):
    """Warmup over 4 steps: steps 1 and 2 train, step 3 is refused. The optimizer's `state_dict()` after the refusal
    is the one before it, `param_groups` included (step 3's learning rate differs from step 2's, so the old early
    write moved it); once the cause is gone, step 3 trains exactly as on a twin that never saw the refusal."""
    sched = {"total_steps": 6, "warmup_steps": 4, "min_lr_frac": 0.1}
    tr, twin = trainer(tmp_path / "a", schedule=sched), trainer(tmp_path / "b", schedule=sched)
    for _ in range(2):
        tr.step_once()
        twin.step_once()
    lr3 = tr.cfg["optim"]["lr"] * T.lr_factor(2, 6, 4, 0.1)
    assert tr.opt.param_groups[0]["lr"] != lr3                     #: the refused step's rate is a different one
    before = copy.deepcopy(tr.opt.state_dict())
    rng = torch.get_rng_state().clone()
    undo = []
    if inject == "gradient":
        _, p = _first(tr, "layers.0.self_attn.v_proj")
        undo.append(p.register_hook(lambda g: g * float("inf")).remove)
    else:
        real = HS.relative_squared_error_sum
        monkeypatch.setattr(HS, "relative_squared_error_sum", lambda h, r, t, i: real(h, r, t, i) * float("inf"))
        undo.append(monkeypatch.undo)
    try:
        with pytest.raises(REFUSAL):
            tr.step_once()
    finally:
        for u in undo:
            u()
    _state_dict_equal(tr.opt.state_dict(), before)
    assert tr.step == 2 and all(p.grad is None for p in tr.student.parameters())
    assert torch.equal(torch.get_rng_state(), rng)
    ev = sorted((Path(tr.out_dir) / "nonfinite").glob("*"))
    assert [q.name for q in ev] == ["step_000003.json"]              #: whole: no temporary file left beside it
    assert strict(ev[0])["lr"] == pytest.approx(lr3)
    tr.step_once()
    twin.step_once()
    for (n, x), (_, y) in zip(tr.student.named_parameters(), twin.student.named_parameters()):
        assert torch.equal(x, y), n
    _state_dict_equal(tr.opt.state_dict(), twin.opt.state_dict())
