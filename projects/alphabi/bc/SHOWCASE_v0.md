# BC policy v0: what it does

Greedy rollouts of the trained policy (closed loop, one joint step per call, ~5 ms per decision) in the minimal-model simulator, next to the CP-SAT optimal plan of the same task. `‖` separates the two arms' actions in one joint step. σ2 = two moves in the same step, σ6 = an arm gripping a tray / drawer while the other acts. Data and model: [README.md](README.md).

## What it can do

| Split | Family | Policy success | Steps vs optimal (successes) |
|---|---|---|---|
| val | rearrange 2 | 2/2 | +0.0 % |
| val | rearrange 3 | 21/21 | +0.8 % |
| val | rearrange 4 | 22/22 | +0.9 % |
| val | rearrange 2 + basket | 12/12 | +0.0 % |
| val | rearrange 2 + heavy | 3/3 | +0.0 % |
| more | rearrange 6 | 24/24 | +1.5 % |
| more | rearrange 8 | 1/1 | +8.3 % |
| more | rearrange 4 + 2 baskets | 12/21 | +7.6 % |
| more | tray with 3 items | 8/14 | +0.0 % |
| combo | rearrange + basket + heavy + tray | 11/27 | +1.9 % |
| module | rearrange + drawer | 0/28 | - |
| module | tray + drawer | 0/18 | - |

## Skill (silo) usage

Counts over the successful rollouts, policy / CP-SAT plan of the same tasks, and over all training labels (each optimal step weighted 1/number of optimal steps).

| Silo | val (policy / CP-SAT) | more (policy / CP-SAT) | combo (policy / CP-SAT) | training labels |
|---|---|---|---|---|
| σ1 moveTo | 125 / 127 | 101 / 83 | 21 / 22 | 1741 |
| σ2 syncMoveTo | 518 / 514 | 710 / 716 | 162 / 154 | 6197 |
| σ3 grasp / release | 598 / 600 | 758 / 788 | 166 / 162 | 7197 |
| σ4 spatialSync (lift) | 0 / 0 | 8 / 8 | 11 / 11 | 48 |
| σ5 handover | 19 / 18 | 22 / 6 | 1 / 0 | 324 |
| σ6 hold | 0 / 0 | 32 / 5 | 10 / 0 | - |
| σ7 insert | 0 / 0 | 0 / 0 | 0 / 0 | - |
| σ9 push | 8 / 8 | 6 / 5 | 12 / 15 | 244 |

## Ten sequences

### 1. `r3-50022` (val): rearrange 3 items across the table: three handovers (σ5) while the other arm works in parallel

Policy: **success**, 14 steps; optimal (CP-SAT) 14 steps.

```
 0: σ1 move(left, l1)
 1: σ3 grasp(left, o1)
 2: σ2 move(left, mid)  ‖  σ2 move(right, mid)
 3: σ5 handover(left, right, mid)
 4: σ2 move(left, l2)  ‖  σ2 move(right, r1)
 5: σ3 grasp(left, o2)  ‖  σ3 release(right, r1)
 6: σ2 move(left, mid)  ‖  σ2 move(right, mid)
 7: σ5 handover(left, right, mid)
 8: σ2 move(left, l3)  ‖  σ2 move(right, r2)
 9: σ3 grasp(left, o3)  ‖  σ3 release(right, r2)
10: σ2 move(left, mid)  ‖  σ2 move(right, mid)
11: σ5 handover(left, right, mid)
12: σ1 move(right, r3)
13: σ3 release(right, r3)
```

### 2. `rh-50009` (val): rearrange + an item too heavy to grasp: pushed (σ9) in parallel with a pick-and-place

Policy: **success**, 8 steps; optimal (CP-SAT) 8 steps.

```
 0: σ2 move(left, l1)  ‖  σ2 move(right, heavy1-from1)
 1: σ3 grasp(left, o2)
 2: σ1 move(left, m1)  ‖  σ9 push(right, heavy1, heavy1-to1)
 3: σ3 release(left, m1)
 4: σ2 move(left, l2)  ‖  σ2 move(right, m1)
 5: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o2)
 6: σ2 move(left, l3)  ‖  σ2 move(right, r2)
 7: σ3 release(left, l3)  ‖  σ3 release(right, r2)
```

### 3. `rb-50006` (val): rearrange + basket: the basket is pushed to the shared zone (σ9), items dropped into it

Policy: **success**, 10 steps; optimal (CP-SAT) 10 steps.

```
 0: σ2 move(left, l1)  ‖  σ2 move(right, basket1-at1)
 1: σ3 grasp(left, o1)  ‖  σ9 push(right, basket1, basket1-m1)
 2: σ2 move(left, m1)  ‖  σ2 move(right, r2)
 3: σ3 release(left, m1)  ‖  σ3 grasp(right, o2)
 4: σ2 move(left, l2)  ‖  σ2 move(right, r3)
 5: σ3 grasp(left, o3)  ‖  σ3 release(right, r3)
 6: σ2 move(left, basket1-m1)  ‖  σ2 move(right, m1)
 7: σ3 release(left, basket1)  ‖  σ3 grasp(right, o1)
 8: σ1 move(right, r1)
 9: σ3 release(right, r1)
```

### 4. `r4-50012` (val): 4 items, all moves synchronous (σ2): the two arms split the work evenly

Policy: **success**, 12 steps; optimal (CP-SAT) 12 steps.

```
 0: σ2 move(left, l3)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, o4)  ‖  σ3 grasp(right, o3)
 2: σ2 move(left, m1)  ‖  σ2 move(right, r3)
 3: σ3 release(left, m1)  ‖  σ3 release(right, r3)
 4: σ2 move(left, l1)  ‖  σ2 move(right, m1)
 5: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o4)
 6: σ2 move(left, m1)  ‖  σ2 move(right, r4)
 7: σ3 release(left, m1)  ‖  σ3 release(right, r4)
 8: σ2 move(left, l2)  ‖  σ2 move(right, m1)
 9: σ3 grasp(left, o2)  ‖  σ3 grasp(right, o1)
10: σ2 move(left, l4)  ‖  σ2 move(right, r1)
11: σ3 release(left, l4)  ‖  σ3 release(right, r1)
```

### 5. `r6-60006` (more): 6 items (training had at most 4): optimal 24 steps

Policy: **success**, 24 steps; optimal (CP-SAT) 24 steps.

```
 0: σ2 move(left, l1)  ‖  σ2 move(right, r1)
 1: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o6)
 2: σ1 move(left, m1)
 3: σ3 release(left, m1)
 4: σ2 move(left, mid)  ‖  σ2 move(right, mid)
 5: σ5 handover(right, left, mid)
 6: σ2 move(left, l8)  ‖  σ2 move(right, m1)
 7: σ3 release(left, l8)  ‖  σ3 grasp(right, o1)
 8: σ2 move(left, l2)  ‖  σ2 move(right, r2)
 9: σ3 grasp(left, o2)  ‖  σ3 release(right, r2)
10: σ1 move(left, m1)
11: σ3 release(left, m1)
12: σ2 move(left, l5)  ‖  σ2 move(right, m1)
13: σ3 grasp(left, o5)  ‖  σ3 grasp(right, o2)
14: σ2 move(left, m1)  ‖  σ2 move(right, r3)
15: σ3 release(left, m1)  ‖  σ3 release(right, r3)
16: σ2 move(left, l3)  ‖  σ2 move(right, m1)
17: σ3 grasp(left, o3)  ‖  σ3 grasp(right, o5)
18: σ2 move(left, l6)  ‖  σ2 move(right, r4)
19: σ3 release(left, l6)  ‖  σ3 release(right, r4)
20: σ1 move(left, l4)
21: σ3 grasp(left, o4)
22: σ1 move(left, l7)
23: σ3 release(left, l7)
```

### 6. `t3-60000` (more): 3 items into a tray, then a bimanual lift (σ4); the first arm holds the tray (σ6) while the other finishes

Policy: **success**, 11 steps; optimal (CP-SAT) 11 steps.

```
 0: σ2 move(left, l1)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, o2)  ‖  σ3 grasp(right, o1)
 2: σ2 move(left, tray1-in-l1)  ‖  σ2 move(right, tray1-in-r1)
 3: σ3 release(left, tray1)  ‖  σ3 release(right, tray1)
 4: σ2 move(left, l2)  ‖  σ2 move(right, tray1-h-r1)
 5: σ3 grasp(left, o3)  ‖  σ3 grasp(right, tray1)
 6: σ1 move(left, tray1-in-l1)  ‖  σ6 hold(right, tray1)
 7: σ3 release(left, tray1)  ‖  σ6 hold(right, tray1)
 8: σ1 move(left, tray1-h-l1)  ‖  σ6 hold(right, tray1)
 9: σ3 grasp(left, tray1)  ‖  σ6 hold(right, tray1)
10: σ4 carry(left, right, tray1, up)
```

### 7. `rb4-60012` (more): 4 items + 2 baskets (more than in training): optimal

Policy: **success**, 20 steps; optimal (CP-SAT) 20 steps.

```
 0: σ2 move(left, basket1-at1)  ‖  σ2 move(right, r4)
 1: σ9 push(left, basket1, basket1-m1)  ‖  σ3 grasp(right, o5)
 2: σ2 move(left, l2)  ‖  σ2 move(right, basket1-m1)
 3: σ3 grasp(left, o2)  ‖  σ3 release(right, basket1)
 4: σ2 move(left, l3)  ‖  σ2 move(right, r2)
 5: σ3 release(left, l3)  ‖  σ3 grasp(right, o1)
 6: σ1 move(right, m1)
 7: σ3 release(right, m1)
 8: σ2 move(left, m1)  ‖  σ2 move(right, r3)
 9: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o4)
10: σ2 move(left, l1)  ‖  σ2 move(right, m1)
11: σ3 release(left, l1)  ‖  σ3 release(right, m1)
12: σ2 move(left, m1)  ‖  σ2 move(right, r1)
13: σ3 grasp(left, o4)  ‖  σ3 grasp(right, o3)
14: σ2 move(left, l4)  ‖  σ2 move(right, r4)
15: σ3 release(left, l4)  ‖  σ3 release(right, r4)
16: σ1 move(right, r5)
17: σ3 grasp(right, o6)
18: σ2 move(left, basket1-m1)  ‖  σ2 move(right, basket1-m1)
19: σ3 release(right, basket1)
```

### 8. `rbht-70008` (combo): unseen combination (rearrange + basket + heavy + tray): every module, optimal

Policy: **success**, 17 steps; optimal (CP-SAT) 17 steps.

```
 0: σ2 move(left, l2)  ‖  σ2 move(right, r1)
 1: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o3)
 2: σ2 move(left, basket1-m1)  ‖  σ2 move(right, m1)
 3: σ3 release(left, basket1-m1)  ‖  σ3 release(right, m1)
 4: σ2 move(left, l1)  ‖  σ2 move(right, r2)
 5: σ3 grasp(left, o4)  ‖  σ3 grasp(right, o2)
 6: σ2 move(left, tray1-in-l1)  ‖  σ2 move(right, r3)
 7: σ3 release(left, tray1)  ‖  σ3 release(right, r3)
 8: σ2 move(left, m1)  ‖  σ2 move(right, basket1-m1)
 9: σ3 grasp(left, o3)  ‖  σ3 grasp(right, o1)
10: σ2 move(left, basket1-at1)  ‖  σ2 move(right, r1)
11: σ3 release(left, basket1)  ‖  σ3 release(right, r1)
12: σ2 move(left, tray1-h-l1)  ‖  σ2 move(right, heavy1-from1)
13: σ3 grasp(left, tray1)  ‖  σ9 push(right, heavy1, heavy1-to1)
14: σ1 move(right, tray1-h-r1)  ‖  σ6 hold(left, tray1)
15: σ3 grasp(right, tray1)  ‖  σ6 hold(left, tray1)
16: σ4 carry(left, right, tray1, up)
```

### 9. `rbht-70001` (combo): FAILURE, unseen combination: an item put on the basket's spot instead of into the basket, then a lift/lower loop

Policy: **failure**, 44 steps; optimal (CP-SAT) 17 steps.

```
 0: σ2 move(left, l3)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, o3)  ‖  σ3 grasp(right, o1)
 2: σ2 move(left, basket1-m1)  ‖  σ2 move(right, m1)
 3: σ3 release(left, basket1-m1)  ‖  σ3 release(right, m1)
 4: σ2 move(left, heavy1-from1)  ‖  σ2 move(right, r1)
 5: σ9 push(left, heavy1, heavy1-to1)  ‖  σ3 grasp(right, o4)
 6: σ2 move(left, m1)  ‖  σ2 move(right, tray1-in-r1)
 7: σ3 grasp(left, o1)  ‖  σ3 release(right, tray1)
 8: σ2 move(left, l2)  ‖  σ2 move(right, tray1-h-r1)
 9: σ3 release(left, l2)
10: σ1 move(left, l1)  ‖  σ3 grasp(right, tray1)
11: σ3 grasp(left, o2)  ‖  σ6 hold(right, tray1)
12: σ1 move(left, l3)  ‖  σ6 hold(right, tray1)
13: σ3 release(left, l3)  ‖  σ6 hold(right, tray1)
14: σ1 move(left, tray1-h-l1)  ‖  σ6 hold(right, tray1)
15: σ3 grasp(left, tray1)  ‖  σ6 hold(right, tray1)
16: σ4 carry(left, right, tray1, up)
17: σ4 carry(left, right, tray1, down)
18: σ4 carry(left, right, tray1, up)
19: σ4 carry(left, right, tray1, down)
20: σ4 carry(left, right, tray1, up)
21: σ4 carry(left, right, tray1, down)
22: σ4 carry(left, right, tray1, up)
    … loops until the step limit (44 steps)
```

CP-SAT plan:

```
 0: σ2 move(left, heavy1-from1)  ‖  σ2 move(right, basket1-at1)
 1: σ9 push(left, heavy1, heavy1-to1)  ‖  σ9 push(right, basket1, basket1-m1)
 2: σ2 move(left, l3)  ‖  σ2 move(right, r2)
 3: σ3 grasp(left, o3)  ‖  σ3 grasp(right, o1)
 4: σ2 move(left, basket1-m1)  ‖  σ2 move(right, m2)
 5: σ3 release(left, basket1)  ‖  σ3 release(right, m2)
 6: σ2 move(left, m2)  ‖  σ2 move(right, r1)
 7: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o4)
 8: σ2 move(left, l2)  ‖  σ2 move(right, tray1-in-r1)
 9: σ3 release(left, l2)
10: σ1 move(left, l1)
11: σ3 grasp(left, o2)  ‖  σ3 release(right, tray1)
12: σ2 move(left, l3)  ‖  σ2 move(right, tray1-h-r1)
13: σ3 release(left, l3)
14: σ1 move(left, tray1-h-l1)  ‖  σ3 grasp(right, tray1)
15: σ3 grasp(left, tray1)  ‖  σ6 hold(right, tray1)
16: σ4 carry(left, right, tray1, up)
```

### 10. `rd-80009` (module): FAILURE, held-out drawer: the policy never opens the drawer and moves around

Policy: **failure**, 40 steps; optimal (CP-SAT) 15 steps.

```
 0: σ2 move(left, l2)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o3)
 2: σ2 move(left, m1)  ‖  σ2 move(right, drawer1-in1)
 3: σ3 release(left, m1)  ‖  σ1 move(right, m1)
 4: σ2 move(left, l1)  ‖  σ2 move(right, drawer1-in1)
 5: σ3 grasp(left, o2)
 6: σ1 move(left, mid)
 7: σ1 move(right, mid)
 8: σ1 move(right, drawer1-in1)
 9: σ1 move(right, mid)
10: σ1 move(right, drawer1-in1)
11: σ1 move(right, mid)
12: σ1 move(right, drawer1-in1)
13: σ1 move(right, mid)
14: σ1 move(right, drawer1-in1)
15: σ1 move(right, mid)
16: σ1 move(right, drawer1-in1)
17: σ1 move(right, mid)
18: σ1 move(right, drawer1-in1)
19: σ1 move(right, mid)
20: σ1 move(right, drawer1-in1)
    … loops until the step limit (40 steps)
```

CP-SAT plan:

```
 0: σ2 move(left, drawer1-h1)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, drawer1)  ‖  σ3 grasp(right, o3)
 2: σ1 joint(left, drawer1, open)  ‖  σ1 move(right, drawer1-in1)
 3: σ3 release(right, drawer1-in1)  ‖  σ6 hold(left, drawer1)
 4: σ3 letgo(left)
 5: σ1 move(left, l1)
 6: σ3 grasp(left, o2)
 7: σ2 move(left, mid)  ‖  σ2 move(right, mid)
 8: σ5 handover(left, right, mid)
 9: σ2 move(left, l2)  ‖  σ2 move(right, r1)
10: σ3 grasp(left, o1)  ‖  σ3 release(right, r1)
11: σ2 move(left, mid)  ‖  σ2 move(right, mid)
12: σ5 handover(left, right, mid)
13: σ1 move(right, r2)
14: σ3 release(right, r2)
```

