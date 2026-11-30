# PDDL Stream
PDDLStream = PDDL + **streams**: a way to plan when actions take continuous values (poses, grasps, robot configurations, trajectories) that have to satisfy geometric constraints.

## What is a stream
- a stream is a **conditional generator**: given input values, it keeps producing output values (possibly infinitely many), e.g. `ik(?b ?p ?g) -> ?q` calls an IK solver, `poses(?b ?r) -> ?p` samples placements in a region, `motion(?q1 ?q2) -> ?t` calls a motion planner.
- it is declared in PDDL style: `:inp`, `:dom` (facts the inputs must satisfy), `:out`, `:cert` (facts every output is guaranteed to satisfy, e.g. `(Kin ?b ?p ?g ?q)`).
- a *test stream* has no outputs: a boolean check, e.g. `cfree(?t ?b ?p)` = collision checker.
- the sampler itself is a black box (Python function); the planner only reasons about the certified facts.

## Difference from PDDL
- **PDDL**: a finite set of objects, so finitely many action instances. Every pose / grasp / configuration has to be written into the problem by hand (pre-discretised).
- **PDDLStream**: the objects are not all given. Streams create new objects during planning, so there can be infinitely many action instances. An action needs certified facts in its preconditions (e.g. `pick` needs `(Kin ?b ?p ?g ?q)`), so it can only use values that a stream has produced and proved valid.
- the planning itself is still done by an ordinary PDDL planner (e.g. Fast Downward). PDDLStream turns the problem into a sequence of finite PDDL problems.

