# cpsat: CP-SAT planner on the minimal silo model

Stages 1–2 of [plan_alphabi.md](../../literature/ideas/plan_alphabi.md): a multi-valued state, one operator per silo
(two for σ3), feasibility given as data, solved with OR-Tools CP-SAT. Step-by-step description of the method and its
results: [METHOD.md](METHOD.md).

This folder holds only the model and the planner. It is one of the three classical baselines of the alphabi planner,
with [../z3_smt](../z3_smt) and [../search_based](../search_based), and it is the **teacher** of the alphabi BC policy
([../alphabi/bc](../alphabi/bc)). Elsewhere:
- the benchmark against Z3: [../alphabi/benchmark/bench.py](../alphabi/benchmark/bench.py);
- MuJoCo execution of a CP-SAT plan: [../alphabi/exec/view_cpsat.py](../alphabi/exec/view_cpsat.py);
- the PDDL domain and task generator: [../common](../common).

Two venvs: OR-Tools 9.15 needs NumPy >= 2, and the simulator (ROS pinocchio) needs NumPy 1.x. `~/.venvs/cpsat` has
ortools + z3-solver 5.3.2 (planning, benchmark). `~/.venvs/armos_ws` runs MuJoCo.

```bash
source ~/.venvs/cpsat/bin/activate && cd projects/cpsat
python -c "import model as Mo, planner as Pl, check
M = Mo.load('../../pddl/tasks/env4_basket_push.pddl', keep_retrievable=True)
r = Pl.plan(M); print(Pl.plan_cost(M, r.plan), Mo.simulate(M, r.plan), check.pddl_check('../../pddl/tasks/env4_basket_push.pddl', M, r.plan))"
```

| File | What |
|---|---|
| `model.py` | The minimal model: state `loc`, `hold`, `ee`, `q`; places; object kinds; converter from an alphabi PDDL problem; reference semantics (`check_act`, `apply_act`, `simulate`), `legal` joint steps, JSON (de)serialisation |
| `planner.py` | CP-SAT encoding (integer state variables, one Boolean per lifted action per step, frame equality per variable), lexicographic steps → duration → energy, growing horizon; `first_steps` (all optimal first steps, for BC labels) |
| `check.py` | Translates a plan back to PDDL actions (`to_pddl`) and validates it with `joint.validate` on `common/domain.pddl` |

Lifted actions: `move(a, n)`, `joint(a, d, open|closed)` (σ1, replaces pull-open σ8), `grasp(a, o)`, `release(a, p)`,
`letgo(a)` (σ3), `carry(o, up|down)` (σ4), `handover(g, n)` (σ5), `push(a, o, to)` (σ9). σ2 and σ6 are plan labels.

Converter assumptions (until scene graphs exist): `reachable`, `push-path` and `handover-point` come from the problem's
static facts and enter only as data. `heavy` and `container` mean not graspable; `self-closing` means a spring joint;
trays are two-handed. The deep-bin rule (`retrievable`) is dropped by default. `keep_retrievable=True` keeps it (solver
`cp1k` in the benchmark), which gives the same rules as the PDDL domain.

Lockstep semantics match the Z3 planner: one action per arm per step, a coupled silo takes both, an object is changed
by at most one action per step, and no arm reaches a place whose owner moves in that step. `simulate` replays every
plan in both orders of each step.
