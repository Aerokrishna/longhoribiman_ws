# A General Task and Motion Planning Framework for Multiple Manipulators
Combines a symbolic task planner, a scheduler that tries robot-to-action assignments, and a motion planner, to find coordinated plans for several arms that share a workspace. Robots are synchronous: every robot starts and ends its action of a step together, and an idle robot gets a NO-OP. The objective is the fewest steps (makespan)


## Methodology
- *Task Planner (Z3SIM)* : input is a PDDL domain, initial state and goal. A modified SMT (Z3) planner does both jobs: it encodes the constraints (preconditions, effects, frame axioms) and searches over the horizon. It is based on the SAT-planning approach.
- instead of one action per time step, it allows **one action per robot per step**. Extra cross-robot mutex constraints make sure simultaneous actions do not conflict: $a^j_{r_i}$ and $a^j_{r_k}$ can run together only if the effects of one do not violate the preconditions of the other.
- output is a set of actions per step, a tuple $s_j = \langle a^j_{r_1}, a^j_{r_2} \rangle$ for two arms. The plan is completely symbolic. It finds a valid plan within $h$ steps (increase $h$ until SAT), so the plan it finds has the fewest steps.
- the only geometry in PDDL is which **reachability region** each robot can reach. Actual poses inside a region are sampled online.
- *Scheduler* : fully grounds the robots. For each step it lists the valid permutations of robot-action assignments (at most $n!$ per step, so 2 for two arms). These permutations are all equivalent for the task planner, but not geometrically. It sorts them by a heuristic: the max Euclidean distance between each robot's base and its action's end-effector pose (smaller is better). It then picks the best one and checks the geometric constraints by motion planning it.
- *Motion Planner* : RRT-Connect over the composite configuration space; a step with simultaneous actions is planned as one coordinated motion. Each action has a goal sampler (IK for grasp, place, handoff poses).

*Steps of Alg. 1* :
- task planner gives a symbolic plan $A$ with steps $s_1 \dots s_\ell$ (incremental Z3, motion constraints $\phi$ so far).
- for each step: take the next best permutation and motion plan it. If it fails, record a motion constraint and try the next permutation.
- if no permutation works, try **sequential fallback**: run the actions of that step one after the other.
- if sequential also fails, stop refining and send **all** collected motion constraints back to the task planner together, then replan. If the task planner runs out of plans, reset the constraints and increase the motion planning time budget.
- anytime: the first plan may contain sequential fallbacks; it keeps searching until a plan with no fallback is found, which is the optimal-makespan coordinated plan.

## Key Takeaways
- task planning is the expensive part, not motion planning, because the joint branching factor is the product of all robots' actions. 
- planner is basically their Z3 (one action per arm per step, cross-arm interference pairs, increase horizon until SAT). What we are missing is the scheduler plus the motion-constraint feedback loop. 

## Limitations
- synchronous steps: a fast robot waits for the slow one, and "optimal" means fewest steps, not time or path quality.
- the scheduler only permutes robot assignments, not objects or poses; rich coupled actions (joint lift, hold) and grasp reasoning are left as future work.
