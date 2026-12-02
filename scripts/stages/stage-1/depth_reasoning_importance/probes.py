"""P1's static reasoning decision probes (data version ``p1_probes@v1``).

Four reasoning types, two template families each: one family per type for the MEASUREMENT set, a different family
(another rule family, another surface) for the independent VALIDATION set. Every problem is produced by a program
from a seeded RNG; its correct candidate is what the program's rule gives, its incorrect candidate is ONE local
reasoning error of a named kind; an independent verifier (brute force over the problem's declared space, written
separately from the generator) re-derives both from the problem's state and checks the problem is not
under-determined. No teacher output decides anything here.

| type | measurement family | validation family | incorrect candidate |
| --- | --- | --- | --- |
| task-contained deduction | ``ded_implication@v1`` (rule chains) | ``ded_ordering@v1`` (height orders) | a reversed implication / a missing premise; the reversed relation |
| inductive rule discovery | ``ind_affine@v1`` (y = a x + b) | ``ind_listmap@v1`` (list operations) | a rule that fits only part of the examples |
| compositional generalization | ``comp_seqops@v1`` (defined sequence operations) | ``comp_functions@v1`` (defined functions) | the operations applied in swapped order |
| abstract / analogical | ``ana_letters@v1`` (letter-shift analogies) | ``ana_objects@v1`` (attribute-step analogies) | the surface value copied from the first pair instead of the relation |

Induction and analogy problems state their rule space in the prompt, and the verifier checks that exactly one rule
of that space fits every example (no under-determined problem is kept).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections.abc import Callable
from dataclasses import dataclass

DATA_VERSION = "p1_probes@v1"
DIMENSIONS = ("task_contained_deduction", "inductive_rule_discovery", "compositional_generalization",
              "abstract_analogical")
INSTRUCTION = "Answer with only the letter of the correct option, A or B."


@dataclass(frozen=True)
class Family:
    family_id: str
    dimension: str
    split: str                                   #: measurement | validation
    generate: Callable[[random.Random, int], dict]
    verify: Callable[[dict], dict]
    template: str                                #: a one-line description of the template


def render(problem: dict, correct_label: str) -> str:
    """The user message: the problem, the decision, the two options (the correct one under ``correct_label``)."""
    a, b = ((problem["correct"], problem["incorrect"]) if correct_label == "A"
            else (problem["incorrect"], problem["correct"]))
    return f"{problem['context']}\n\nQuestion: {problem['decision']}\n\nA. {a}\nB. {b}\n\n{INSTRUCTION}"


# ---- task-contained deduction ------------------------------------------------------------------------------------

ATOMS = ("blicket", "dax", "wug", "fep", "toma", "zorp", "kiki", "mipp", "nerb", "plon", "quiv", "rask", "sned",
         "tulp", "vorm", "yeek", "glon", "hask", "jorb", "lunt", "pim", "drel", "fosk", "grul")


def _lit(atom: str) -> str:
    return f"the {atom} is lit"


def gen_implication(rng: random.Random, i: int) -> dict:
    """A chain of 2-3 implications from a fact; the correct conclusion is the end of the chain. Incorrect: a
    reversed implication (affirming the consequent of a rule whose consequent is derived) or a missing premise (the
    conclusion of a two-premise rule whose second premise is never established)."""
    k = rng.choice((2, 3))
    mech = ("reversed_implication", "missing_premise")[i % 2]
    atoms = rng.sample(ATOMS, 10)
    chain, rest = atoms[: k + 1], atoms[k + 1:]
    rules = [[[chain[j]], chain[j + 1]] for j in range(k)]
    if mech == "reversed_implication":
        d = rest[0]
        rules.append([[d], chain[rng.randint(1, k)]])
    else:
        e, d = rest[0], rest[1]
        rules.append([[chain[rng.randint(0, k - 1)], e], d])
    u, v, w = rest[2], rest[3], rest[4]
    rules += [[[u], v], [[v], w]]                                   #: an unrelated chain that never starts
    facts = [chain[0], rest[5]]
    rng.shuffle(rules)
    rng.shuffle(facts)

    def rule_text(r):
        ante = " and ".join(_lit(x) for x in r[0])
        return f"- If {ante}, then {_lit(r[1])}."
    context = ("Every rule below always holds. A statement that the rules and facts do not force may be false.\n"
               "Rules:\n" + "\n".join(rule_text(r) for r in rules) + "\nFacts:\n"
               + "\n".join(f"- {_lit(f)[0].upper() + _lit(f)[1:]}." for f in facts))
    return {"state": {"rules": rules, "facts": facts, "steps": k},
            "context": context, "decision": "Which statement must be true?",
            "correct": f"The {chain[k]} is lit.", "incorrect": f"The {d} is lit.", "mechanism": mech,
            "canonical": json.dumps([sorted(map(json.dumps, rules)), sorted(facts), chain[k], d])}


def verify_implication(p: dict) -> dict:
    rules, facts = p["state"]["rules"], p["state"]["facts"]
    atoms = sorted({x for r in rules for x in r[0]} | {r[1] for r in rules} | set(facts))
    models = []
    for bits in itertools.product((False, True), repeat=len(atoms)):
        val = dict(zip(atoms, bits))
        if all(val[f] for f in facts) and all(val[r[1]] or not all(val[x] for x in r[0]) for r in rules):
            models.append(val)
    c, w = p["correct"].split()[1], p["incorrect"].split()[1]
    known, depth, frontier = set(facts), {f: 0 for f in facts}, True     #: forward chaining, for the step count
    while frontier:
        frontier = False
        for r in rules:
            if all(x in known for x in r[0]) and r[1] not in known:
                known.add(r[1])
                depth[r[1]] = 1 + max(depth[x] for x in r[0])
                frontier = True
    return {"correct_entailed": all(m[c] for m in models), "incorrect_not_entailed": not all(m[w] for m in models),
            "models": len(models), "derivation_steps": depth.get(c),
            "ok": bool(models) and all(m[c] for m in models) and not all(m[w] for m in models)
            and depth.get(c, 0) >= 2}


NAMES = ("Abel", "Bryn", "Cato", "Dara", "Elio", "Fenn", "Gila", "Hana", "Ivo", "Jada", "Kian", "Lior", "Mira", "Nils",
         "Oda", "Pia", "Quin", "Rhea", "Sol", "Tove", "Uma", "Vito", "Wren", "Yara", "Zeno", "Ilse", "Remy", "Tarik",
         "Noor", "Ezra")


def gen_ordering(rng: random.Random, i: int) -> dict:
    """Five people, four adjacent height comparisons (as taller-than or shorter-than); the question pair is 2-4
    apart. Incorrect: the reversed relation."""
    order = rng.sample(NAMES, 5)
    facts = []
    for j in range(4):
        hi, lo = order[j], order[j + 1]
        facts.append(f"{hi} is taller than {lo}." if rng.random() < 0.5 else f"{lo} is shorter than {hi}.")
    rng.shuffle(facts)
    d = (2, 3, 4)[i % 3]
    a = rng.randint(0, 4 - d)
    x, y = order[a], order[a + d]
    context = ("Five people compare their heights. No two of them have the same height.\n"
               + "\n".join(f"- {f}" for f in facts))
    return {"state": {"facts": facts, "people": sorted(order), "distance": d},
            "context": context, "decision": "Which statement must be true?",
            "correct": f"{x} is taller than {y}.", "incorrect": f"{y} is taller than {x}.",
            "mechanism": "reversed_relation", "canonical": json.dumps([sorted(facts), x, y])}


def verify_ordering(p: dict) -> dict:
    people = p["state"]["people"]

    def holds(perm, fact):
        w = fact.rstrip(".").split()
        rank = {n: k for k, n in enumerate(perm)}                     #: 0 = tallest
        return rank[w[0]] < rank[w[-1]] if w[2] == "taller" else rank[w[0]] > rank[w[-1]]
    consistent = [perm for perm in itertools.permutations(people) if all(holds(perm, f) for f in p["state"]["facts"])]
    return {"orders_consistent": len(consistent),
            "correct_holds": all(holds(o, p["correct"]) for o in consistent),
            "incorrect_fails": all(not holds(o, p["incorrect"]) for o in consistent),
            "ok": len(consistent) >= 1 and all(holds(o, p["correct"]) for o in consistent)
            and all(not holds(o, p["incorrect"]) for o in consistent)}


# ---- inductive rule discovery ------------------------------------------------------------------------------------

AFFINE_A, AFFINE_B = range(2, 10), range(0, 21)


def gen_affine(rng: random.Random, i: int) -> dict:
    """y = a x + b from three examples; the question asks y for a new x. Incorrect: a rule of the declared space that
    fits the FIRST example only (slope off by one)."""
    while True:
        a, b = rng.choice(AFFINE_A), rng.choice(AFFINE_B)
        xs = rng.sample(range(1, 13), 3)
        q = rng.randint(13, 25)
        ys = [a * x + b for x in xs]
        y = a * q + b
        options = []
        for a2 in (a - 1, a + 1):
            b2 = ys[0] - a2 * xs[0]
            if a2 in AFFINE_A and b2 in AFFINE_B:
                y2 = a2 * q + b2
                if y2 != y and len(str(y2)) == len(str(y)):
                    options.append((a2, b2, y2))
        if options:
            a2, b2, y2 = rng.choice(options)
            break
    context = ("A hidden rule turns each input number x into an output y = a * x + b, where a is a whole number "
               "from 2 to 9 and b is a whole number from 0 to 20. The same rule produced every example.\nExamples:\n"
               + "\n".join(f"- x = {x} gives y = {yy}" for x, yy in zip(xs, ys)))
    return {"state": {"examples": [[x, yy] for x, yy in zip(xs, ys)], "query": q, "distractor_rule": [a2, b2]},
            "context": context, "decision": f"For x = {q}, what is y?",
            "correct": f"y = {y}", "incorrect": f"y = {y2}", "mechanism": "partial_fit_rule",
            "canonical": json.dumps([xs, ys, q])}


def verify_affine(p: dict) -> dict:
    ex, q = p["state"]["examples"], p["state"]["query"]
    fits = [(a, b) for a in AFFINE_A for b in AFFINE_B if all(a * x + b == y for x, y in ex)]
    want = {a * q + b for a, b in fits}
    got_c, got_w = int(p["correct"].split("= ")[1]), int(p["incorrect"].split("= ")[1])
    partial = [(a, b) for a in AFFINE_A for b in AFFINE_B
               if a * q + b == got_w and 0 < sum(a * x + b == y for x, y in ex) < len(ex)]
    return {"rules_consistent": len(fits), "correct_is_the_rule": want == {got_c},
            "incorrect_from_a_partial_fit": bool(partial), "incorrect_fits_no_consistent_rule": got_w not in want,
            "ok": len(fits) == 1 and want == {got_c} and bool(partial) and got_w not in want}


LIST_OPS: dict[str, Callable[[list], list]] = {
    "reverse the list": lambda x: x[::-1],
    "sort the list from smallest to largest": lambda x: sorted(x),
    "sort the list from largest to smallest": lambda x: sorted(x, reverse=True),
    "move the first element to the end": lambda x: x[1:] + x[:1],
    "move the last element to the front": lambda x: x[-1:] + x[:-1],
    "swap the first and the last element": lambda x: x[-1:] + x[1:-1] + x[:1],
    "add 1 to every element (9 becomes 0)": lambda x: [(v + 1) % 10 for v in x],
    "subtract 1 from every element (0 becomes 9)": lambda x: [(v - 1) % 10 for v in x],
}


def _fmt(xs) -> str:
    return "[" + ", ".join(str(v) for v in xs) + "]"


def gen_listmap(rng: random.Random, i: int) -> dict:
    """One of eight declared list operations, two examples, a query list. The first example is ambiguous between the
    hidden operation and another one; the second rules the other out. Incorrect: the other operation's output (a
    rule that fits only the first example)."""
    names = list(LIST_OPS)
    while True:
        h, d = rng.sample(names, 2)
        f, g = LIST_OPS[h], LIST_OPS[d]
        x1 = None
        for _ in range(3000):
            cand = [rng.randrange(10) for _ in range(5)]
            if f(cand) == g(cand) and f(cand) != cand:
                x1 = cand
                break
        if x1 is None:
            continue
        for _ in range(200):
            x2 = rng.sample(range(10), 5)
            q = rng.sample(range(10), 5)
            if (f(x2) != g(x2) and f(q) != g(q) and q != x1 and q != x2
                    and [n for n in names if LIST_OPS[n](x1) == f(x1) and LIST_OPS[n](x2) == f(x2)] == [h]):
                break
        else:
            continue
        break
    menu = "; ".join(f"({k + 1}) {n}" for k, n in enumerate(names))
    context = (f"A hidden rule maps every input list to an output list. The rule is exactly one of these: {menu}. "
               "The same rule produced every example.\nExamples:\n"
               f"- {_fmt(x1)} becomes {_fmt(f(x1))}\n- {_fmt(x2)} becomes {_fmt(f(x2))}")
    return {"state": {"examples": [[x1, f(x1)], [x2, f(x2)]], "query": q, "hidden": h, "partial": d},
            "context": context, "decision": f"What does {_fmt(q)} become?",
            "correct": _fmt(f(q)), "incorrect": _fmt(g(q)), "mechanism": "partial_fit_rule",
            "canonical": json.dumps([x1, x2, q, h])}


def _list_ops_independent() -> dict[str, Callable[[tuple], tuple]]:
    """The eight operations again, written over tuples by index arithmetic (the verifier's own implementation)."""
    def rev(t):
        return tuple(t[len(t) - 1 - k] for k in range(len(t)))

    def rot_l(t):
        return tuple(t[(k + 1) % len(t)] for k in range(len(t)))

    def rot_r(t):
        return tuple(t[(k - 1) % len(t)] for k in range(len(t)))

    def swap_ends(t):
        idx = list(range(len(t)))
        idx[0], idx[-1] = idx[-1], idx[0]
        return tuple(t[k] for k in idx)
    return {"reverse the list": rev, "sort the list from smallest to largest": lambda t: tuple(sorted(t)),
            "sort the list from largest to smallest": lambda t: tuple(sorted(t)[::-1]),
            "move the first element to the end": rot_l, "move the last element to the front": rot_r,
            "swap the first and the last element": swap_ends,
            "add 1 to every element (9 becomes 0)": lambda t: tuple((v + 1) % 10 for v in t),
            "subtract 1 from every element (0 becomes 9)": lambda t: tuple((v + 9) % 10 for v in t)}


def _parse_list(s: str) -> tuple:
    return tuple(int(v) for v in s.strip("[]").split(", "))


def verify_listmap(p: dict) -> dict:
    ops = _list_ops_independent()
    ex, q = p["state"]["examples"], tuple(p["state"]["query"])
    fits = [n for n, op in ops.items() if all(op(tuple(a)) == tuple(b) for a, b in ex)]
    partial = [n for n, op in ops.items() if op(tuple(ex[0][0])) == tuple(ex[0][1])
               and op(tuple(ex[1][0])) != tuple(ex[1][1])]
    c, w = _parse_list(p["correct"]), _parse_list(p["incorrect"])
    return {"rules_consistent": len(fits), "correct_is_the_rule": len(fits) == 1 and ops[fits[0]](q) == c,
            "incorrect_from_a_partial_fit": any(ops[n](q) == w for n in partial), "differ": c != w,
            "ok": len(fits) == 1 and ops[fits[0]](q) == c and any(ops[n](q) == w for n in partial) and c != w}


# ---- compositional generalization --------------------------------------------------------------------------------

SEQ_WORDS = ("fox", "owl", "cat", "bee", "elk", "yak", "ant", "emu", "ram", "cod")
OP_NAMES = ("zim", "kor", "lup", "vex", "tam", "rif", "nok", "sul", "pex", "dov")
SEQ_OPS: dict[str, Callable[[list], list]] = {
    "reverse the sequence": lambda x: x[::-1],
    "move the first item to the end": lambda x: x[1:] + x[:1],
    "move the last item to the front": lambda x: x[-1:] + x[:-1],
    "swap the first two items": lambda x: x[1:2] + x[:1] + x[2:],
    "swap the last two items": lambda x: x[:-2] + x[-1:] + x[-2:-1],
    "swap the first and the last item": lambda x: x[-1:] + x[1:-1] + x[:1],
}


def _apply(ops: dict, seq, order) -> list:
    out = list(seq)
    for name in order:
        out = ops[name](out)
    return out


def gen_seqops(rng: random.Random, i: int) -> dict:
    """Four operations defined in the prompt under invented names, a start sequence of five items, a composition of
    two or three of them. Incorrect: two adjacent operations of the composition applied in swapped order."""
    while True:
        behaviours = rng.sample(list(SEQ_OPS), 4)
        names = rng.sample(OP_NAMES, 4)
        defs = dict(zip(names, behaviours))
        start = rng.sample(SEQ_WORDS, 5)
        n = (2, 3)[i % 2]
        order = rng.sample(names, n)
        swap_at = 0 if n == 2 else rng.choice((0, 1))
        wrong = list(order)
        wrong[swap_at], wrong[swap_at + 1] = wrong[swap_at + 1], wrong[swap_at]
        ops = {nm: SEQ_OPS[b] for nm, b in defs.items()}
        right, bad = _apply(ops, start, order), _apply(ops, start, wrong)
        if right != bad and right != start:
            break
    context = ("Each operation below changes a sequence of five items.\nOperations:\n"
               + "\n".join(f"- {nm}: {defs[nm]}." for nm in names)
               + f"\nStart with the sequence: {', '.join(start)}.")
    steps = ", then ".join(order)
    return {"state": {"definitions": defs, "start": start, "order": order, "swapped_order": wrong},
            "context": context, "decision": f"Apply {steps}. What is the final sequence?",
            "correct": ", ".join(right), "incorrect": ", ".join(bad), "mechanism": "swapped_order",
            "canonical": json.dumps([sorted(defs.items()), start, order])}


def verify_seqops(p: dict) -> dict:
    """Each behaviour as an index permutation applied to a tuple (the verifier's own implementation)."""
    perms = {"reverse the sequence": (4, 3, 2, 1, 0), "move the first item to the end": (1, 2, 3, 4, 0),
             "move the last item to the front": (4, 0, 1, 2, 3), "swap the first two items": (1, 0, 2, 3, 4),
             "swap the last two items": (0, 1, 2, 4, 3), "swap the first and the last item": (4, 1, 2, 3, 0)}
    st = p["state"]

    def run(order):
        t = tuple(st["start"])
        for nm in order:
            t = tuple(t[k] for k in perms[st["definitions"][nm]])
        return ", ".join(t)
    c, w = run(st["order"]), run(st["swapped_order"])
    return {"correct_is_the_composition": c == p["correct"], "incorrect_is_the_swapped_order": w == p["incorrect"],
            "differ": c != w, "ok": c == p["correct"] and w == p["incorrect"] and c != w}


FN_NAMES = ("mav", "dek", "pon", "sar", "vil", "gup", "tez", "rov")


def _fn_text(name: str, a: int, b: int) -> str:
    lhs = "x" if a == 1 else f"{a}x"
    return f"{name}(x) = {lhs}" + ("" if b == 0 else f" + {b}" if b > 0 else f" - {-b}")


def gen_functions(rng: random.Random, i: int) -> dict:
    """Three affine functions defined under invented names, a start number, two of them composed. Incorrect: the
    composition in swapped order."""
    while True:
        names = rng.sample(FN_NAMES, 3)
        fns = {}
        for nm in names:
            a = rng.choice((1, 2, 3))
            b = rng.choice([v for v in range(-9, 10) if v != 0])
            fns[nm] = (a, b)
        x0 = rng.randint(2, 9)
        f1, f2 = rng.sample(names, 2)

        def ap(nm, x):
            return fns[nm][0] * x + fns[nm][1]
        right, bad = ap(f2, ap(f1, x0)), ap(f1, ap(f2, x0))
        if right != bad and right > 0 and bad > 0 and len(str(right)) == len(str(bad)):
            break
    context = ("Three functions are defined as follows.\n" + "\n".join(f"- {_fn_text(nm, *fns[nm])}" for nm in names))
    return {"state": {"functions": fns, "start": x0, "order": [f1, f2]},
            "context": context, "decision": f"Start with {x0}. Apply {f1}, then apply {f2}. What is the result?",
            "correct": f"The result is {right}.", "incorrect": f"The result is {bad}.", "mechanism": "swapped_order",
            "canonical": json.dumps([sorted(fns.items()), x0, f1, f2])}


def verify_functions(p: dict) -> dict:
    st = p["state"]
    x = st["start"]
    for nm in st["order"]:
        a, b = st["functions"][nm]
        x = a * x + b
    y = st["start"]
    for nm in reversed(st["order"]):
        a, b = st["functions"][nm]
        y = a * y + b
    c, w = int(p["correct"].split()[-1].rstrip(".")), int(p["incorrect"].split()[-1].rstrip("."))
    return {"correct_is_the_composition": c == x, "incorrect_is_the_swapped_order": w == y, "differ": x != y,
            "ok": c == x and w == y and x != y}


# ---- abstract / analogical ---------------------------------------------------------------------------------------

LETTERS = "cdefghijklmnopqrstuvw"                     #: two letters of room at both ends: a shift of 2 never wraps
SHIFTS = (-2, -1, 1, 2)


def _shift(s: str, pos: int, k: int) -> str:
    return s[:pos] + chr(ord(s[pos]) + k) + s[pos + 1:]


def _spaced(s: str) -> str:
    return " ".join(s)


def gen_letters(rng: random.Random, i: int) -> dict:
    """Two pairs related by one rule (the letter at one position moves k places in the alphabet), a third string to
    complete. Incorrect: the letter at that position copied from the first pair's result (the surface value) instead
    of the relation applied to the third string."""
    while True:
        pos, k = rng.randrange(4), rng.choice(SHIFTS)
        s1, s2, t = ("".join(rng.choice(LETTERS) for _ in range(4)) for _ in range(3))
        if len({s1[pos], s2[pos], t[pos]}) < 3:
            continue
        r1, r2, rt = _shift(s1, pos, k), _shift(s2, pos, k), _shift(t, pos, k)
        copy = t[:pos] + r1[pos] + t[pos + 1:]
        if copy not in (rt, t) and len({s1, s2, t}) == 3:
            break
    context = ("In each pair, the second string is made from the first by one rule: the letter at one fixed position "
               "moves the same number of places (one or two) forward or backward in the alphabet; the other letters "
               "stay. The same rule applies to every pair.\nPairs:\n"
               f"- {_spaced(s1)} -> {_spaced(r1)}\n- {_spaced(s2)} -> {_spaced(r2)}")
    return {"state": {"pairs": [[s1, r1], [s2, r2]], "target": t, "position": pos, "shift": k},
            "context": context, "decision": f"Complete with the same rule: {_spaced(t)} -> ?",
            "correct": _spaced(rt), "incorrect": _spaced(copy), "mechanism": "surface_copy",
            "canonical": json.dumps([s1, s2, t, pos, k])}


def verify_letters(p: dict) -> dict:
    st = p["state"]
    rel = [(pos, k) for pos in range(4) for k in SHIFTS
           if all(len(a) == 4 and 0 <= LETTERS.find(a[pos]) and ord(a[pos]) + k == ord(b[pos])
                  and a[:pos] + a[pos + 1:] == b[:pos] + b[pos + 1:] for a, b in st["pairs"])]
    t = st["target"]
    outs = {t[:pos] + chr(ord(t[pos]) + k) + t[pos + 1:] for pos, k in rel}
    c, w = p["correct"].replace(" ", ""), p["incorrect"].replace(" ", "")
    first_result = st["pairs"][0][1]
    copy_ok = any(w == t[:pos] + first_result[pos] + t[pos + 1:] for pos, _ in rel)
    return {"relations_consistent": len(rel), "correct_is_the_relation": outs == {c},
            "incorrect_is_the_surface_copy": copy_ok, "differ": c != w,
            "ok": len(rel) == 1 and outs == {c} and copy_ok and c != w}


SIZES = ("tiny", "small", "medium", "large", "huge")
COLORS = ("red", "orange", "yellow", "green", "blue", "purple")
SHAPES = ("circle", "triangle", "square", "pentagon", "hexagon")
ATTRS = (("size", SIZES, False), ("color", COLORS, True), ("shape", SHAPES, True))


def _obj(o: dict) -> str:
    return f"a {o['size']} {o['color']} {o['shape']}"


def _step(o: dict, rel: dict) -> dict | None:
    out = {}
    for name, values, cyc in ATTRS:
        j = values.index(o[name]) + rel[name]
        if cyc:
            j %= len(values)
        elif not 0 <= j < len(values):
            return None
        out[name] = values[j]
    return out


def gen_objects(rng: random.Random, i: int) -> dict:
    """Objects with a size, a color and a shape; one rule steps one or two attributes one place along their stated
    order. Incorrect: the changed attributes copied literally from the first pair's result."""
    while True:
        n_changed = (1, 2)[i % 2]
        changed = rng.sample([a[0] for a in ATTRS], n_changed)
        rel = {name: (rng.choice((-1, 1)) if name in changed else 0) for name, _, _ in ATTRS}

        def rand_obj():
            return {name: rng.choice(values) for name, values, _ in ATTRS}
        s1, s2, t = rand_obj(), rand_obj(), rand_obj()
        r1, r2, rt = _step(s1, rel), _step(s2, rel), _step(t, rel)
        if None in (r1, r2, rt):
            continue
        if any(len({s1[a], s2[a], t[a]}) < 3 for a in changed):
            continue
        copy = {**t, **{a: r1[a] for a in changed}}
        if copy != rt and copy != t:
            break
    context = ("Objects have a size, a color and a shape. Sizes in order: tiny, small, medium, large, huge. Colors in "
               "order: red, orange, yellow, green, blue, purple (after purple comes red again). Shapes in order: "
               "circle, triangle, square, pentagon, hexagon (after hexagon comes circle again). In each pair, the "
               "second object is made from the first by the same rule: the rule moves some attributes one step "
               "forward or backward in their order and leaves the others unchanged.\nPairs:\n"
               f"- {_obj(s1)} -> {_obj(r1)}\n- {_obj(s2)} -> {_obj(r2)}")
    return {"state": {"pairs": [[s1, r1], [s2, r2]], "target": t, "relation": rel},
            "context": context, "decision": f"Complete with the same rule: {_obj(t)} -> ?",
            "correct": _obj(rt), "incorrect": _obj(copy), "mechanism": "surface_copy",
            "canonical": json.dumps([s1, s2, t, rel], sort_keys=True)}


def verify_objects(p: dict) -> dict:
    st = p["state"]
    space = [dict(zip(("size", "color", "shape"), d)) for d in itertools.product((-1, 0, 1), repeat=3)
             if any(d)]

    def apply(o, rel):                                   #: the verifier's own stepping
        out = {}
        for name, values, cyc in ATTRS:
            j = values.index(o[name]) + rel[name]
            if not cyc and not 0 <= j < len(values):
                return None
            out[name] = values[j % len(values)]
        return out
    rels = [r for r in space if all(apply(a, r) == b for a, b in st["pairs"])]
    outs = {_obj(apply(st["target"], r)) for r in rels if apply(st["target"], r)}
    changed = [a for a in ("size", "color", "shape") if rels and rels[0][a]]
    copy = _obj({**st["target"], **{a: st["pairs"][0][1][a] for a in changed}}) if rels else None
    return {"relations_consistent": len(rels), "correct_is_the_relation": outs == {p["correct"]},
            "incorrect_is_the_surface_copy": copy == p["incorrect"], "differ": p["correct"] != p["incorrect"],
            "ok": len(rels) == 1 and outs == {p["correct"]} and copy == p["incorrect"]
            and p["correct"] != p["incorrect"]}


FAMILIES: dict[str, Family] = {f.family_id: f for f in (
    Family("ded_implication@v1", "task_contained_deduction", "measurement", gen_implication, verify_implication,
           "rules 'If the X is lit, then the Y is lit.' and facts; which statement must be true"),
    Family("ded_ordering@v1", "task_contained_deduction", "validation", gen_ordering, verify_ordering,
           "four adjacent height comparisons among five people; which comparison must be true"),
    Family("ind_affine@v1", "inductive_rule_discovery", "measurement", gen_affine, verify_affine,
           "three (x, y) examples of y = a x + b in a stated range; y for a new x"),
    Family("ind_listmap@v1", "inductive_rule_discovery", "validation", gen_listmap, verify_listmap,
           "two list examples of one of eight stated operations; the output for a new list"),
    Family("comp_seqops@v1", "compositional_generalization", "measurement", gen_seqops, verify_seqops,
           "four invented-name operations on five-item sequences; the result of a 2-3 step composition"),
    Family("comp_functions@v1", "compositional_generalization", "validation", gen_functions, verify_functions,
           "three invented-name affine functions; the result of a two-step composition"),
    Family("ana_letters@v1", "abstract_analogical", "measurement", gen_letters, verify_letters,
           "two letter-string pairs under one letter-shift rule; complete a third"),
    Family("ana_objects@v1", "abstract_analogical", "validation", gen_objects, verify_objects,
           "two object pairs under one attribute-step rule; complete a third"),
)}


def family_rng(family_id: str, seed: int) -> random.Random:
    return random.Random(f"{DATA_VERSION}|{family_id}|{int(seed)}")


def problem_id(family_id: str, canonical: str) -> str:
    return hashlib.sha256(f"{DATA_VERSION}|{family_id}|{canonical}".encode()).hexdigest()[:20]


def generate_family(family_id: str, n: int, seed: int, *, max_draws: int = 10000) -> list[dict]:
    """``n`` distinct problems of one family (distinct by canonical content), each verified. A problem the verifier
    rejects, or a repeat, is skipped and counted, never repaired."""
    fam = FAMILIES[family_id]
    rng = family_rng(family_id, seed)
    out, seen, rejected, repeats, draws = [], set(), 0, 0, 0
    while len(out) < n:
        draws += 1
        if draws > max_draws:
            raise RuntimeError(f"{family_id}: {n} verified distinct problems not reached in {max_draws} draws")
        p = fam.generate(rng, len(out))
        if p["canonical"] in seen:
            repeats += 1
            continue
        if p["correct"] == p["incorrect"]:
            rejected += 1
            continue
        v = fam.verify(p)
        if not v["ok"]:
            rejected += 1
            continue
        seen.add(p["canonical"])
        out.append({"problem_id": problem_id(family_id, p["canonical"]), "group_id": None,
                    "family_id": family_id, "dimension": fam.dimension, "split": fam.split,
                    "template": fam.template, "data_version": DATA_VERSION, "seed": int(seed), "index": len(out),
                    **{k: p[k] for k in ("context", "decision", "correct", "incorrect", "mechanism", "state")},
                    "verifier": v})
    for p in out:
        p["group_id"] = p["problem_id"]
    stats = {"draws": draws, "rejected_by_verifier_or_equal_candidates": rejected, "repeats_skipped": repeats}
    for p in out:
        p["family_generation"] = stats
    return out


__all__ = ["DATA_VERSION", "DIMENSIONS", "FAMILIES", "Family", "INSTRUCTION", "generate_family", "render"]
