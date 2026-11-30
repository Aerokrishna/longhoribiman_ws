# PDDL as the world-state / planning-problem representation
What PDDL commits us to, where it generalizes and where it does not, and what else has been tried.

## Recap: what a PDDL model is
- **Domain** (once per task family): types, predicates, and action schemas with preconditions and add/delete effects.
- **Problem** (once per instance): objects, initial state as ground atoms, and goal formula.
- Closed world: an atom not listed is false. A plan is a sequence of ground actions from init to goal.
- Everything that connects it to a robot lies outside PDDL: perception → symbols (a classifier $\phi_p(x)$ per predicate), symbols → motion (skill parameters), and execution monitoring.

---

## Advantages
- **Goal generalization:** a new goal is just a new `:goal` line, with no retraining.
- **Object generalization:** lifted schemas work for any number of objects.
- **Long horizons:** strong heuristics and SAT/SMT planners, with no compounding error.
- **Guarantees:** plans are sound, complete, and provably optimal w.r.t. the model.
- **Interpretable:** plans can be inspected, and a failure points to a specific precondition.
- **No data needed:** the model is written, not learned.
- **Modular:** decoupled from motion and control, and maps naturally onto a fixed skill library.
- **Tooling:** mature planners and validators, and a good target language for LLMs.

## Disadvantages (generalization)
- **Symbol grounding:** every predicate needs a hand-tuned perception classifier, which breaks on new objects and scenes.
- **Domain engineering:** new task types need new predicates and operators written by hand.
- **Model exploitation:** the planner exploits any gap in the model, so preconditions get patched case by case.
- **Qualification / ramification:** not every precondition or side effect can be listed.
- **Geometry gap:** symbolically valid plans may have no feasible motion.
- **Fixed abstraction:** region discretizations and the predicate granularity are chosen per scene.
- **Closed world:** all objects must be known up front.
- **Determinism / full observability:** no noisy effects, failures, or occlusion in classical PDDL.
- **Time and concurrency:** sequential, instantaneous actions by default; durative extensions are weakly supported.
- **Crisp goals:** vague goals ("tidy", "about half") cannot be expressed without inventing predicates.
- **Scalability:** grounding grows exponentially with action arity and object count, and joint actions grow worse.
- **No learning:** the model does not adapt when skills behave differently from their symbolic description.

---

## Alternatives

### A. Extensions of PDDL
Most extensions make the language more expressive while keeping it hand-written. Successive PDDL versions added:
- numeric fluents and durative actions;
- derived predicates;
- trajectory constraints and preferences;
- continuous processes and events;
- probabilistic and partially observable variants;
- multi-agent and hierarchical (HTN) variants.

For robotics, the key step was linking symbols to geometry: external samplers or solvers are called during planning to produce grasps, poses, IK solutions, and collision-free paths. Belief-space variants plan over uncertainty and sensing actions. None of these remove the need to hand-design predicates and their grounding.

### B. Keep symbolic planning, learn the symbols
This line keeps the classical planner but learns what is hand-written in PDDL. Approaches include:
- deriving the propositions a fixed skill set needs from the skills' initiation and effect sets;
- learning discrete latent states directly from images;
- learning operators, samplers, and new predicates from demonstrations;
- training predicate classifiers using action outcomes as weak labels.

More recently, vision-language models evaluate or invent predicates with an open vocabulary. Generalized planning learns relational policies that solve every instance of a domain.

### C. LLMs / VLMs together with PDDL
Here foundation models handle specification and grounding, and a classical planner handles correctness. LLMs or VLMs translate natural language and images into PDDL problem files, and the parser, validator, or planner feeds errors back for repair. Some work has the LLM write or extend the domain itself, building an operator library as new tasks arrive. Others generate programs that act as generalized plans. A common framing is "LLM proposes, sound verifier checks", because LLMs alone plan unreliably on long or combinatorial problems.

### D. Representations without hand-designed predicates
These approaches drop explicit symbols, or derive them automatically:
- **LLM/VLM planners** reason directly in language over a skill library, sometimes with feasibility checks or closed-loop feedback.
- **Constraint-based methods** express task stages as continuous geometric costs (e.g. on keypoints) and solve them by optimization. Optimization-based TAMP puts the discrete mode switches inside one trajectory program.
- **Scene graphs** built automatically from perception provide relational state.
- **Learned world models** plan in latent or feature space toward goal images.
- **Diffusion and video models** generate trajectories or visual plans.
- **End-to-end language/goal-conditioned policies (VLAs)** leave planning implicit.
- **Temporal logic specifications** give richer goals with correct-by-construction controllers.

## Comparison

| Approach | Abstraction designed by | Perception grounding | Long horizon | Guarantees | New-task generalization |
|---|---|---|---|---|---|
| A. PDDL + extensions | Human | Hand-written | Strong | Sound, complete, optimal | Within vocabulary only |
| B. Learned symbols | Data | Learned | Strong | Relative to learned model | Within training distribution |
| C. LLM/VLM + PDDL | Human or LLM | Open-vocab VLM | Strong | Relative to model; VLM errors | Good, limited by VLM accuracy |
| D. LLM planners | None explicit | Language | Weak–moderate | None | Semantically good, combinatorially poor |
| D. Constraint / optimization | Human or VLM costs | Geometric features | Moderate | Local optimality | Good for manipulation stages |
| D. World models / diffusion / VLAs | Learned implicitly | Implicit | Weak | None | Limited by data |
