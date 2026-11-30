# Self-supervised training without the CP-SAT teacher (pilot, 2026-11-19)

Question: can the GNN be trained without CP-SAT labels, from data the rules generate on their own? Two parts:

1. **Replacement**: a model trained only on self-generated data, compared with m0 (100% CP-SAT labels).
2. **Label efficiency**: does pretraining on self-generated data reduce the CP-SAT labels needed?

Code: [selfsup.py](../selfsup.py) (data), [run_selfsup.sh](../run_selfsup.sh) (training runs). Results on
alakazam-ada, 2026-11-19 (12:12 → 14:24).

---

## 1. Method

Inspiration: RoboCook (Shi et al. 2023, [arXiv 2306.14447](https://arxiv.org/abs/2306.14447)). RoboCook samples
random actions, rolls them through a learned dynamics model and trains a goal-conditioned policy on
(state, reached state) → the sampled action. There every goal is one action away; the long horizon comes from
human subgoals (one per tool). Our tasks need 5-40 joint steps with no subgoals, so the recipe is extended. The
dynamics are the exact rules (`rules.py`); CP-SAT is never called.

| Step | What |
|---|---|
| 1. scene | a training scene (`generator.build(family, seed)` of a `data/train.jsonl` record); its own goal is discarded |
| 2. start | the initial state, or (prob. 0.5) the state after 1-10 random legal joint steps |
| 3. walk | 20-150 legal joint steps (`R.legal`), novelty-biased: p(step) ∝ exp(4 · (new object placements − 2 · revisited state)) |
| 4. goal | hindsight: the object → region / grasp point → pose facts that differ between start and end (objects in a hand left out); prob. 0.2 a random non-empty subset |
| 5. clean-up | rules only: truncate at the first state where the goal holds; cut state cycles; greedy justification (drop a primitive and every later one that becomes illegal, keep the drop if the goal still holds); merge single-arm primitives into joint steps where legal |
| 6. label | every state of the cleaned plan: label = its step (one label, `complete = False`), ctg = remaining steps (an upper bound) |

Output in the format of `data.py`, so `train.py` is used unchanged.

### Design choices found in smoke tests (200 scenes each)

| Walk | Goal facts (mean) | Plan length median (p10 / p90) |
|---|---|---|
| uniform, ≤ 40 steps | 1.09 | 4 (2 / 5) |
| uniform, ≤ 200 steps | 1.37 | 4 (2 / 9) |
| novelty 4, 20-150 steps, subset 0 | 2.06 | 7 (4 / 15) |
| CP-SAT training tasks (reference) | 3.54 | 12 (5 / 17) |

Uniform walks undo most of what they do, so hindsight goals stay trivial; the novelty bias is what gives multi-
object goals.

### Label quality (CP-SAT used only to score, 120 walks, 20 s budget, all proved)

| Labels | Plan length / optimum (mean) | median | optimal plans |
|---|---|---|---|
| cleaned (used) | 1.23 | 1.00 | 56% |
| raw walk, truncated at the goal (RoboCook as is) | 5.40 | 4.88 | 7% |

The clean-up is essential: labelling the action that happened to be taken (RoboCook's label) is useless here.

### Data

- `data/ss_train.jsonl`: 17,903 walks from the 5,969 scenes of `train.jsonl` (3 walks per scene), **130,464
  examples**, plan length median 6 (mean 7.3; raw walk to the goal 61.6). 949 s on 11 laptop processes.
- `data/train3.jsonl`, `data/train10.jsonl`: random 3% / 10% of the `train.jsonl` tasks (seed 0): 179 tasks /
  2,678 examples and 596 tasks / 9,056 examples.

---

## 2. Experiment

All runs: m0's settings (no blocked relation, no relaxed-plan features), 30 epochs, batch 64, lr 1e-3, evaluated on
`val` (8,925 examples with CP-SAT optimal labels: accuracy) and 120 greedy rollouts on val tasks (success, share
solved at optimal length), as m0.

| Run | Trained on | Start |
|---|---|---|
| m0 (reference, 2026-10) | `train` (100% CP-SAT, 90k examples) | scratch |
| ss1 | `ss_train` only (no CP-SAT) | scratch |
| c3 / c10 | `train3` / `train10` | scratch |
| ss1_ft3 / ss1_ft10 | `train3` / `train10` | ss1 |

Server: phase 1 (ss1, c3, c10 in parallel; ss1 16 threads, 239 s / epoch), phase 2 (the two fine-tunes); 2 h 12 min
in total.

---

## 3. Results (epoch 30)

| Run | CP-SAT labels | Val accuracy | Rollouts solved | At optimal length |
|---|---|---|---|---|
| m0 | 100% | 0.966 | **96.7%** | 63.3% |
| ss1 | none | 0.756 (best 0.791, epoch 6) | **55.8%** (best 60.8%, epoch 15) | 30.0% |
| c3 | 3% | 0.868 | 74.2% | 40.0% |
| ss1_ft3 | 3% | 0.881 | **83.3%** | 40.0% |
| c10 | 10% | 0.921 | 89.2% | 50.0% |
| ss1_ft10 | 10% | 0.921 | **92.5%** | 53.3% |

Per category, solved / optimal / tasks (epoch 30):

| Category | m0 | ss1 | c3 | ss1_ft3 | c10 | ss1_ft10 |
|---|---|---|---|---|---|---|
| rearr | 30/21/31 | 23/15/31 | 26/13/31 | 29/16/31 | 30/15/31 | 30/20/31 |
| artic | 30/19/31 | 18/7/31 | 23/11/31 | 26/14/31 | 30/19/31 | 31/15/31 |
| assem | 25/20/25 | 14/9/25 | 18/12/25 | 22/10/25 | 21/13/25 | 22/16/25 |
| artic+rearr | 13/9/14 | 6/2/14 | 11/8/14 | 10/4/14 | 13/10/14 | 14/8/14 |
| artic+assem+rearr | 13/5/13 | 5/2/13 | 8/1/13 | 11/2/13 | 10/1/13 | 11/3/13 |
| artic+assem | 3/2/4 | 1/1/4 | 2/2/4 | 1/1/4 | 2/1/4 | 2/1/4 |
| assem+rearr | 2/0/2 | 0/0/2 | 1/1/2 | 1/1/2 | 1/1/2 | 1/1/2 |

Learning speed (rollouts solved at epoch 5): c3 35.8% vs ss1_ft3 73.3%; c10 56.7% vs ss1_ft10 84.2%.

---

## 4. Conclusions

- **No replacement.** Walks alone solve 56-61% of val tasks against m0's 97%, and half as many at optimal length.
  Rearrangement is learned reasonably (23/31); articulated, assembly and mixed tasks are weak. Val accuracy peaks at
  epoch 6 and then falls: the model learns the walks' bias (plans 1.23× the optimum; goals of about 2 facts vs 3.5).
- **Useful as pretraining only when labels are scarce.** At 3% of the CP-SAT tasks, +11 tasks (83.3% vs 74.2%:
  between c3 and c10, roughly a doubling of labels) and a much faster start; no gain at optimal length. At 10%, +4
  tasks, within noise (one seed, binomial standard error about 3 tasks on 120).
- **Practical value now is small**: CP-SAT labelling of training-size tasks is cheap. Where it could matter is
  beyond CP-SAT's reach (12-20 objects, E1 in [cpsat_vs_gnn.md](cpsat_vs_gnn.md)), which needs richer walk goals
  first.

Caveats: one seed per run; val rollouts only (no held-out, large or stress sets, no DAgger); m0 is the reference,
not m3d4.

---

## 5. Possible next steps (not started)

- Richer goals: longer walks, goal facts from several walk segments, walks from larger scenes, to close the
  2 vs 3.5 facts gap.
- Seeds: 3 seeds for c3 / ss1_ft3 to confirm the 3% gain.
- Held-out sets (heldout_newtype, unlock_heldout, large_test) for ss1_ft vs c: does walk diversity help
  generalisation even where it does not help val?

---

## 6. Commands

```bash
# data (laptop, 11 processes, about 16 min)
python selfsup.py --scenes train --walks 3 --min-len 20 --max-len 150 --novelty 4 --p-subset 0.2 --out ss_train -j 11
python selfsup.py --scenes train --limit 200 --walks 2 --raw --out ss_smoke_raw -j 10      # RoboCook-style labels

# training (server; copy selfsup.py, run_selfsup.sh, data/ss_train.jsonl, data/train3.jsonl, data/train10.jsonl)
PY=python bash run_selfsup.sh 32 2>&1 | tee -a out/logs/selfsup.log
```

Logs: `out/logs/{selfsup,ss1,c3,c10,ss1_ft3,ss1_ft10}.log`; models and per-epoch logs: `out/{ss1,c3,c10,ss1_ft3,ss1_ft10}/`.
