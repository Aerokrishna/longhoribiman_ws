# minimal: the minimal graph model (rules, CP-SAT teacher, task generator)

Implements [minimal_graph_alphabi.md](../../literature/ideas/minimal_graph_alphabi.md): rules, teacher,
generator, graph encoder, network, labelling and behaviour cloning. The older model (`projects/cpsat`,
`projects/alphabi`) is untouched.

Notes, plans and run instructions are in [docs/](docs/): [mcts_ei.md](docs/mcts_ei.md) (search + expert iteration,
results in §8), [train_machine.md](docs/train_machine.md) (the server), [steps/](docs/steps/) (the build steps).

Python: `env -u PYTHONNOUSERSITE ~/miniconda3/envs/dqn/bin/python` (PyTorch + OR-Tools). `~/.venvs/cpsat/bin/python`
works for everything except training.

| File | What |
|---|---|
| `task.py` | Task (objects, regions, grasp points, privileged facts marked `[P]`), State (`at`, `hold`, `loc`), actions, JSON |
| `rules.py` | The 10 rules: `check` (preconditions), `apply` (effects); flags `accessible`, `empty`, `reach`; `legal` joint steps; `goal_holds`; `validate` |
| `cpsat.py` | The same rules as CP-SAT constraints: `plan` (fewest joint steps, then fewest arm actions), `first_steps` (every optimal first step) |
| `search.py` | Breadth-first search over `rules.legal` (exact optimum on small tasks, to check the teacher) |
| `builder.py` | Helper to write a task by hand |
| `generator.py` | Random tasks from type-based modules; `--show`, `--report` |
| `splits.py` | train / val (quota: 25% rearrangement, 25% articulated, 20% assembly, 20% two categories, 10% all three) / single / more / combo / newtype / nested |
| `graph.py` | State -> graph: 16 node features, 6 relations (each also reversed), candidate slots |
| `net.py` | Policy-value GNN |
| `data.py` | Labels tasks with the teacher: every state of an optimal plan, plus async examples (one arm busy, the other chooses alone) |
| `train.py` | Behaviour cloning; validation accuracy (lockstep / async); rollouts on the rules |
| `run_m0.sh` | First round: label train and val, then train run `m0` (log: `out/logs/m0.log`) |
| `tests/` | `test_rules.py` (each rule), `test_teacher.py` (teacher against the rules), `scenes.py` (hand-written tasks) |

```bash
cd projects/minimal
PY=~/.venvs/cpsat/bin/python
$PY tests/test_rules.py
$PY tests/test_teacher.py                       # a few minutes
$PY generator.py --family nested --seed 1 --show
$PY generator.py --report --per-family 20 -j 4
```

## State

- `at[arm]`: a region or grasp point, or `None` (the hand is at no node: start of a task, a hand left behind when
  the object it was at was carried away, a hand stopped mid-move).
- `hold[arm]`: a 1-arm object, a grasp point, or `None`.
- `loc[x]`: region of every movable object (`None`: in a hand, or a 2-arm object in the air); for an articulated
  grasp point, its pose region (closed / open).

Nodes of a movable object move with it. `where(n)` is the static place a node is at: where its object stands, or
where the hand holding it is. Reach of such a node is looked up at that place (`Task.reach_on` can override it per
place, e.g. a tray's left grasp point is reached by the left arm only).

## Joint steps

A two-arm action alone (carry, handover); one single-arm action; or one action per arm that is valid in both orders
with the same result. An arm without an action that grips something is labelled `hold` (rule 10), so a joint step
has one form only.

## Teacher

`cpsat.plan(T)` minimises joint steps, then arm actions (no durations). It plans from `T.init`, so any state can be
labelled: `plan(T.with_init(s))`. Every plan is replayed through `rules.py` before it is returned.

Checks in `tests/test_teacher.py`:
1. In sampled states, the encoding allows exactly the joint steps of `rules.legal`, with the same next states.
2. The optimal step count equals breadth-first search on small tasks.
3. Every step of `first_steps` is legal and starts an optimal plan.

## Generator

Modules by type: `items`, `heavy`, `carry`, `container(joint, kind)`, `stack`, `assembly(base)`, `nested`.
A drawer is `container(prismatic, fixed)`, a fridge `container(revolute, fixed)`, a jar `container(screw, 1)`,
a bin `container(none, p)`, a tray `container(none, 2)`. Which arm reaches what is random.

## MCTS policy improvement on large tasks (6-10 objects)

| File | What |
|---|---|
| `large_set.py` | large tasks (`mix-more` 6-8, `mix-large` 9-10 objects) with CP-SAT's best plan within 60 s, no proof required -> `data/large_{train,test}.jsonl` |
| `mcts.py` | MCTS labels: PUCT with the policy prior, exact goal check, masking, greedy rollouts (no value head) -> `data/mctsN.jsonl` (training format) and `data/mctsN.summary.json` |
| `tests/eval_large.py` | greedy / mask / search on `large_test`, `val`, `unlock` against the reference length T |
| `tests/prior_search.py` | prior-guided search at runtime (depth, top-k, exact goal check, masking) |
| `run_mcts_round.sh` | one round end to end: `bash run_mcts_round.sh 32 m2 1`, then `bash run_mcts_round.sh 32 mc1 2` |
