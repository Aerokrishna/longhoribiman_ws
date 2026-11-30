# Task and Skill Planning: Hierarchical Robot Planning with Black-Box Skills
TAMP where actions are pre-existing **black-box skills** (learned, force-controlled, playback, built-in) instead of pure motion plans. The planner never models how a skill works inside, only *where* it can start and end. Hedegaard et al., ICRA 2026.

## Methodology (new parts only)
- **Kinematic envelope** $\lambda(\mathcal{I})$: a skill's precondition with the non-geometric facts removed (e.g. *dirty*, *open*), leaving only poses and configurations. This is the **geometric constraint** motion planners can reach. The non-geometric part is left to the symbolic plan.
- **CIP** (from Abbatematteo et al. 2024) = **head** motion plan into the envelope → the **black-box skill** → **tail** motion plan back to free space. Skills are glued by tail → head motion, so their start and end sets never need to meet.
- **Endpoint selection is the hard part.** The skill's start configuration must let it succeed among the other objects, and its end configuration must allow the next head. These lie in narrow regions, so plain RRT/PRM is not enough. Instead, ATAM (Shah et al. 2020) does it:
  1. a symbolic planner (**not named**; one skill per step, *sequential*) gives the plan, with the continuous arguments as placeholder symbols (entity abstraction);
  2. refinement samples endpoints inside the envelope and motion plans the head and tail. *Their change:* the skill itself is not motion planned; the black-box policy is called instead;
  3. if refinement fails (e.g. an object blocks the head), the cause goes back as a symbolic fact and the planner replans. This solves non-monotonic tasks (open the door, then close it).
- Demos only: a bimanual iiwa (grasp → open jar with both hands → scoop → spread) and Spot (a 14-skill multi-room task). No quantitative results.

## Relevance to us
- Our executor already does head/tail: the σ1 hover / pre-grasp moves are heads, and the retreats are tails. **Not new for us.**
- **Worth taking:** the refinement-failure → symbolic fact → replan loop. Our planner assumes every plan refines, and the sim only checks the facts afterwards.
- One envelope per silo would let any controller in that silo sit behind one PDDL action.

## Limitations
- Sequential plans with no concurrency between arms. "Bimanual" only happens inside one skill.
- Predicates and envelopes are hand-written, and skills are object-specific (`Spread(knife, bread)`).
- A failure of the black-box skill itself is not modelled.
- Mostly an integration of existing work (CIPs + ATAM); no numbers.
