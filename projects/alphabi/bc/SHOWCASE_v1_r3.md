# BC policy v1_r3: what it does

Greedy rollouts of the trained policy (closed loop, one joint step per call, ~5 ms per decision) in the minimal-model simulator, next to the CP-SAT optimal plan of the same task. `‖` separates the two arms' actions in one joint step. σ2 = two moves in the same step, σ6 = an arm gripping a tray / drawer while the other acts. Data and model: [README.md](README.md).

## What it can do

| Split | Family | Policy success | Steps vs optimal (successes) |
|---|---|---|---|
| val | rearrange 2 | 2/2 | +0.0 % |
| val | rearrange 3 | 21/21 | +0.4 % |
| val | rearrange 4 | 22/22 | +0.3 % |
| val | rearrange 2 + basket | 12/12 | +0.0 % |
| val | rearrange 2 + heavy | 3/3 | +0.0 % |
| more | rearrange 6 | 24/24 | +2.3 % |
| more | rearrange 8 | 1/1 | +12.5 % |
| more | rearrange 4 + 2 baskets | 20/21 | +4.0 % |
| more | tray with 3 items | 14/14 | +0.0 % |
| combo | rearrange + basket + heavy + tray | 27/27 | +2.4 % |
| module | rearrange + drawer | 28/28 | +1.1 % |
| module | tray + drawer | 18/18 | +0.0 % |

## Skill (silo) usage

Counts over the successful rollouts, policy / CP-SAT plan of the same tasks, and over all training labels (each optimal step weighted 1/number of optimal steps).

| Silo | val (policy / CP-SAT) | more (policy / CP-SAT) | combo (policy / CP-SAT) | training labels |
|---|---|---|---|---|
| σ1 moveTo | 125 / 127 | 173 / 108 | 55 / 53 | 1741 |
| σ2 syncMoveTo | 518 / 514 | 854 / 918 | 372 / 362 | 6197 |
| σ3 grasp / release | 600 / 600 | 1004 / 1014 | 386 / 368 | 7197 |
| σ4 spatialSync (lift) | 0 / 0 | 14 / 14 | 27 / 27 | 48 |
| σ5 handover | 18 / 18 | 7 / 6 | 1 / 1 | 324 |
| σ6 hold | 0 / 0 | 0 / 19 | 0 / 14 | - |
| σ7 insert | 0 / 0 | 0 / 0 | 0 / 0 | - |
| σ9 push | 8 / 8 | 8 / 6 | 38 / 46 | 244 |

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
 7: σ3 grasp(right, o1)
 8: σ3 release(left, basket1)  ‖  σ1 move(right, r1)
 9: σ3 release(right, r1)
```

### 4. `r4-50012` (val): 4 items, all moves synchronous (σ2): the two arms split the work evenly

Policy: **success**, 12 steps; optimal (CP-SAT) 12 steps.

```
 0: σ2 move(left, l1)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o3)
 2: σ2 move(left, m1)  ‖  σ2 move(right, r3)
 3: σ3 release(left, m1)  ‖  σ3 release(right, r3)
 4: σ2 move(left, l3)  ‖  σ2 move(right, m1)
 5: σ3 grasp(left, o4)  ‖  σ3 grasp(right, o1)
 6: σ2 move(left, m1)  ‖  σ2 move(right, r1)
 7: σ3 release(left, m1)  ‖  σ3 release(right, r1)
 8: σ2 move(left, l2)  ‖  σ2 move(right, m1)
 9: σ3 grasp(left, o2)  ‖  σ3 grasp(right, o4)
10: σ2 move(left, l4)  ‖  σ2 move(right, r4)
11: σ3 release(left, l4)  ‖  σ3 release(right, r4)
```

### 5. `r6-60006` (more): 6 items (training had at most 4): optimal 24 steps

Policy: **success**, 24 steps; optimal (CP-SAT) 24 steps.

```
 0: σ1 move(left, l1)
 1: σ3 grasp(left, o1)
 2: σ2 move(left, m1)  ‖  σ2 move(right, m1)
 3: σ3 release(left, m1)
 4: σ1 move(left, l2)  ‖  σ3 grasp(right, o1)
 5: σ3 grasp(left, o2)  ‖  σ1 move(right, r2)
 6: σ1 move(left, m1)  ‖  σ3 release(right, r2)
 7: σ3 release(left, m1)  ‖  σ1 move(right, m1)
 8: σ1 move(left, l5)  ‖  σ3 grasp(right, o2)
 9: σ3 grasp(left, o5)
10: σ2 move(left, m1)  ‖  σ2 move(right, r3)
11: σ3 release(left, m1)  ‖  σ3 release(right, r3)
12: σ2 move(left, l3)  ‖  σ2 move(right, r1)
13: σ3 grasp(left, o3)  ‖  σ3 grasp(right, o6)
14: σ1 move(left, l6)
15: σ3 release(left, l6)
16: σ2 move(left, mid)  ‖  σ2 move(right, mid)
17: σ5 handover(right, left, mid)
18: σ2 move(left, l8)  ‖  σ2 move(right, m1)
19: σ3 release(left, l8)  ‖  σ3 grasp(right, o5)
20: σ2 move(left, l4)  ‖  σ2 move(right, r4)
21: σ3 grasp(left, o4)  ‖  σ3 release(right, r4)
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
 4: σ1 move(left, l2)
 5: σ3 grasp(left, o3)
 6: σ1 move(left, tray1-in-l1)
 7: σ3 release(left, tray1)
 8: σ2 move(left, tray1-h-l1)  ‖  σ2 move(right, tray1-h-r1)
 9: σ3 grasp(left, tray1)  ‖  σ3 grasp(right, tray1)
10: σ4 carry(left, right, tray1, up)
```

### 7. `rb4-60012` (more): 4 items + 2 baskets (more than in training): optimal

Policy: **success**, 20 steps; optimal (CP-SAT) 20 steps.

```
 0: σ2 move(left, l2)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, o2)  ‖  σ3 grasp(right, o1)
 2: σ2 move(left, l3)  ‖  σ2 move(right, m1)
 3: σ3 release(left, l3)  ‖  σ3 release(right, m1)
 4: σ2 move(left, m1)  ‖  σ2 move(right, r3)
 5: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o4)
 6: σ2 move(left, l1)  ‖  σ2 move(right, m2)
 7: σ3 release(left, l1)  ‖  σ3 release(right, m2)
 8: σ2 move(left, m2)  ‖  σ2 move(right, r5)
 9: σ3 grasp(left, o4)  ‖  σ3 grasp(right, o6)
10: σ2 move(left, l4)  ‖  σ2 move(right, m1)
11: σ3 release(left, l4)  ‖  σ3 release(right, m1)
12: σ2 move(left, m1)  ‖  σ2 move(right, r4)
13: σ3 grasp(left, o6)  ‖  σ3 grasp(right, o5)
14: σ2 move(left, basket1-at1)  ‖  σ2 move(right, basket1-m1)
15: σ3 release(left, basket1)  ‖  σ3 release(right, basket1-m1)
16: σ2 move(left, basket1-m1)  ‖  σ2 move(right, r1)
17: σ3 grasp(left, o5)  ‖  σ3 grasp(right, o3)
18: σ2 move(left, basket1-at1)  ‖  σ2 move(right, r4)
19: σ3 release(left, basket1)  ‖  σ3 release(right, r4)
```

### 8. `rbht-70008` (combo): unseen combination (rearrange + basket + heavy + tray): every module, optimal

Policy: **success**, 17 steps; optimal (CP-SAT) 17 steps.

```
 0: σ2 move(left, l2)  ‖  σ2 move(right, r2)
 1: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o2)
 2: σ2 move(left, m1)  ‖  σ2 move(right, r3)
 3: σ3 release(left, m1)  ‖  σ3 release(right, r3)
 4: σ2 move(left, basket1-at1)  ‖  σ2 move(right, heavy1-from1)
 5: σ9 push(left, basket1, basket1-m1)  ‖  σ9 push(right, heavy1, heavy1-to1)
 6: σ2 move(left, l1)  ‖  σ2 move(right, r1)
 7: σ3 grasp(left, o4)  ‖  σ3 grasp(right, o3)
 8: σ2 move(left, tray1-in-l1)  ‖  σ2 move(right, basket1-m1)
 9: σ3 release(left, tray1)  ‖  σ3 release(right, basket1)
10: σ1 move(right, m1)
11: σ3 grasp(right, o1)
12: σ1 move(right, r1)
13: σ3 release(right, r1)
14: σ2 move(left, tray1-h-l1)  ‖  σ2 move(right, tray1-h-r1)
15: σ3 grasp(left, tray1)  ‖  σ3 grasp(right, tray1)
16: σ4 carry(left, right, tray1, up)
```

### 9. `rbht-70001` (combo): FAILURE, unseen combination: an item put on the basket's spot instead of into the basket, then a lift/lower loop

Policy: **success**, 17 steps; optimal (CP-SAT) 17 steps.

```
 0: σ2 move(left, heavy1-from1)  ‖  σ2 move(right, r2)
 1: σ9 push(left, heavy1, heavy1-to1)  ‖  σ3 grasp(right, o1)
 2: σ2 move(left, l3)  ‖  σ2 move(right, m1)
 3: σ3 grasp(left, o3)  ‖  σ3 release(right, m1)
 4: σ1 move(left, m2)
 5: σ3 release(left, m2)
 6: σ2 move(left, m1)  ‖  σ2 move(right, m2)
 7: σ3 grasp(left, o1)  ‖  σ3 grasp(right, o3)
 8: σ2 move(left, l2)  ‖  σ2 move(right, basket1-at1)
 9: σ3 release(left, l2)  ‖  σ3 release(right, basket1)
10: σ2 move(left, l1)  ‖  σ2 move(right, r1)
11: σ3 grasp(left, o2)  ‖  σ3 grasp(right, o4)
12: σ2 move(left, l3)  ‖  σ2 move(right, tray1-in-r1)
13: σ3 release(left, l3)  ‖  σ3 release(right, tray1)
14: σ2 move(left, tray1-h-l1)  ‖  σ2 move(right, tray1-h-r1)
15: σ3 grasp(left, tray1)  ‖  σ3 grasp(right, tray1)
16: σ4 carry(left, right, tray1, up)
```

### 10. `rd-80009` (module): FAILURE, held-out drawer: the policy never opens the drawer and moves around

Policy: **success**, 15 steps; optimal (CP-SAT) 15 steps.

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

