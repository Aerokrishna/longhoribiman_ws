"""Parse and ground the PDDL subset used in pddl/: STRIPS + typing + negative preconditions + equality + action costs.

Grounding compiles away static facts (predicates no action changes) and atoms that no reachable action changes,
and drops actions that are not reachable in the delete relaxation. What is left is a propositional model over
integer atom ids, which both planners use.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field


# ------------------------------------------------------------------------------------------------------- parsing
def _tokens(text: str) -> list[str]:
    text = re.sub(r";[^\n]*", "", text).lower()
    return re.findall(r"[()]|[^\s()]+", text)


def _sexpr(tokens: list[str]):
    stack: list[list] = [[]]
    for tok in tokens:
        if tok == "(":
            stack.append([])
        elif tok == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    assert len(stack) == 1 and len(stack[0]) == 1, "unbalanced parentheses"
    return stack[0][0]


def _typed_list(items: list[str]) -> list[tuple[str, str]]:
    """`a b - t c` -> [(a, t), (b, t), (c, object)]."""
    out, pending, i = [], [], 0
    while i < len(items):
        if items[i] == "-":
            out += [(name, items[i + 1]) for name in pending]
            pending, i = [], i + 2
        else:
            pending.append(items[i])
            i += 1
    return out + [(name, "object") for name in pending]


def _section(expr: list, key: str):
    for part in expr[2:]:
        if isinstance(part, list) and part and part[0] == key:
            return part
    return None


@dataclass
class Schema:
    name: str
    params: list[tuple[str, str]]  # (variable, type)
    pre: list[tuple[bool, tuple]]  # (positive?, (pred, *terms)); pred "=" for equality
    add: list[tuple]
    dele: list[tuple]
    cost: int


@dataclass
class Domain:
    name: str
    parents: dict[str, str]  # type -> parent type
    predicates: dict[str, list[tuple[str, str]]]
    constants: list[tuple[str, str]]
    schemas: dict[str, Schema]


@dataclass
class Problem:
    name: str
    objects: list[tuple[str, str]]
    init: set[tuple]
    goal: list[tuple[bool, tuple]]


def _literals(expr) -> list[tuple[bool, tuple]]:
    if not expr:
        return []
    if expr[0] == "and":
        return [lit for part in expr[1:] for lit in _literals(part)]
    if expr[0] == "not":
        return [(False, tuple(expr[1]))]
    return [(True, tuple(expr))]


def _effects(expr) -> tuple[list[tuple], list[tuple], int]:
    add, dele, cost = [], [], 0
    parts = expr[1:] if expr and expr[0] == "and" else [expr]
    for part in parts:
        if part[0] == "increase":
            assert part[1] == ["total-cost"], f"only (increase (total-cost) n) is supported: {part}"
            cost += int(part[2])
        elif part[0] == "not":
            dele.append(tuple(part[1]))
        else:
            add.append(tuple(part))
    return add, dele, cost


def parse_domain(text: str) -> Domain:
    expr = _sexpr(_tokens(text))
    assert expr[0] == "define" and expr[1][0] == "domain"
    parents = {name: parent for name, parent in _typed_list(_section(expr, ":types")[1:] if _section(expr, ":types")
                                                            else [])}
    predicates = {p[0]: _typed_list(p[1:]) for p in (_section(expr, ":predicates") or [None])[1:]}
    constants = _typed_list((_section(expr, ":constants") or [None])[1:])
    schemas = {}
    for part in expr[2:]:
        if not (isinstance(part, list) and part[0] == ":action"):
            continue
        keys = dict(zip(part[2::2], part[3::2]))
        add, dele, cost = _effects(keys[":effect"])
        schemas[part[1]] = Schema(part[1], _typed_list(keys.get(":parameters", [])),
                                  _literals(keys.get(":precondition", [])), add, dele, cost)
    return Domain(expr[1][1], parents, predicates, constants, schemas)


def parse_problem(text: str) -> Problem:
    expr = _sexpr(_tokens(text))
    assert expr[0] == "define" and expr[1][0] == "problem"
    objects = _typed_list((_section(expr, ":objects") or [None])[1:])
    init = {tuple(f) for f in _section(expr, ":init")[1:] if f[0] != "="}  # drops (= (total-cost) 0)
    goal = _literals(_section(expr, ":goal")[1])
    return Problem(expr[1][1], objects, init, goal)


# ------------------------------------------------------------------------------------------------------ grounding
@dataclass
class Action:
    name: str  # "(move-to left home-l l1)"
    schema: str
    args: tuple[str, ...]
    arms: tuple[str, ...]  # arm slots this action takes
    pre: frozenset[int]
    pre_neg: frozenset[int]
    add: frozenset[int]
    dele: frozenset[int]
    cost: int


@dataclass
class Task:
    domain: Domain
    problem: Problem
    arms: tuple[str, ...]
    atoms: list[tuple]  # id -> atom (fluent atoms only)
    index: dict[tuple, int]
    init: frozenset[int]
    goal: frozenset[int]
    goal_neg: frozenset[int]
    actions: list[Action]
    static: set[tuple] = field(default_factory=set)  # true atoms that never change (statics + constant fluents)

    def show(self, ids) -> list[str]:
        return sorted("(" + " ".join(self.atoms[i]) + ")" for i in ids)


def _subtypes(parents: dict[str, str], root: str) -> set[str]:
    out = {root}
    changed = True
    while changed:
        changed = False
        for t, p in parents.items():
            if p in out and t not in out:
                out.add(t)
                changed = True
    return out


def ground(domain: Domain, problem: Problem) -> Task:
    objects = domain.constants + problem.objects
    by_type = {t: [o for o, ot in objects if ot in _subtypes(domain.parents, t)]
               for t in set(domain.parents) | set(domain.parents.values()) | {"object"}}
    arms = tuple(by_type.get("arm", []))
    assert arms, "the problem declares no objects of type arm"

    changing = {lit[0] for s in domain.schemas.values() for lit in s.add + s.dele}
    init = set(problem.init)

    # 1. instantiate every schema, checking static preconditions and equality on the spot
    raw = []
    for s in domain.schemas.values():
        variables = [v for v, _ in s.params]
        for combo in itertools.product(*(by_type[t] for _, t in s.params)):
            sub = dict(zip(variables, combo))
            bind = lambda atom: tuple([atom[0]] + [sub.get(term, term) for term in atom[1:]])
            ok, pre, pre_neg = True, [], []
            for positive, atom in s.pre:
                g = bind(atom)
                if g[0] == "=":
                    ok = (g[1] == g[2]) == positive
                elif g[0] not in changing:
                    ok = (g in init) == positive
                else:
                    (pre if positive else pre_neg).append(g)
                if not ok:
                    break
            if not ok:
                continue
            add = {bind(a) for a in s.add}
            dele = {bind(d) for d in s.dele} - add  # PDDL: add wins
            arm_args = tuple(dict.fromkeys(sub[v] for v, t in s.params if t in _subtypes(domain.parents, "arm")))
            raw.append((s, combo, arm_args, pre, pre_neg, add, dele))

    # 2. delete-relaxed reachability: keep actions whose positive preconditions can become true
    reached = set(init)
    alive = [False] * len(raw)
    changed = True
    while changed:
        changed = False
        for k, (_, _, _, pre, _, add, _) in enumerate(raw):
            if not alive[k] and all(p in reached for p in pre):
                alive[k] = changed = True
                reached |= add
    raw = [r for r, keep in zip(raw, alive) if keep]

    # 3. atoms no remaining action changes are constant: evaluate them against init and drop violated actions
    touched = {a for r in raw for a in r[5] | r[6]}
    kept = []
    for r in raw:
        _, _, _, pre, pre_neg, _, _ = r
        if all(p in init for p in pre if p not in touched) and not any(p in init for p in pre_neg if p not in touched):
            kept.append(r)
    for positive, atom in problem.goal:
        assert atom in touched or (atom in init) == positive, f"goal atom {atom} can never hold"

    atoms = sorted(touched)
    index = {a: i for i, a in enumerate(atoms)}
    ids = lambda xs: frozenset(index[x] for x in xs if x in index)
    actions, seen = [], set()
    for s, combo, arm_args, pre, pre_neg, add, dele in kept:
        assert arm_args, f"action {s.name} takes no arm parameter, so it has no slot"
        a = Action("(" + " ".join((s.name,) + combo) + ")", s.name, combo, arm_args,
                   ids(pre), ids(pre_neg), ids(add), ids(dele), s.cost)
        key = (frozenset(a.arms), a.pre, a.pre_neg, a.add, a.dele, a.cost)  # e.g. (lift left right t) = (lift right left t)
        if key not in seen:
            seen.add(key)
            actions.append(a)
    static = {a for a in init if a not in index}
    return Task(domain, problem, arms, atoms, index, ids(init),
                ids(a for p, a in problem.goal if p), ids(a for p, a in problem.goal if not p),
                actions, static)


def load(domain_path: str, problem_path: str) -> Task:
    with open(domain_path) as f:
        domain = parse_domain(f.read())
    with open(problem_path) as f:
        problem = parse_problem(f.read())
    return ground(domain, problem)
