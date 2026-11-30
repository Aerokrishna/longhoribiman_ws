# Toward Efficient Task Planning for Dual-Arm Tabletop Object Rearrangement
Two arms sharing a workspace, it is not entirely reachable by a single arm. There are objects in this workspace which need to be manipulated (common workspace). Need to develop a scheduling pick-n-place sequence that can be distributed between two arms.


## Methodology
- Two primitives : pick-n-place and handoff. Pick an object and place it in a collision free goal pose.
- dependency graph : an object $o_i$ depends on $o_j$ if $o_i$ goal pose is same as $o_j$ start pose. (they draw a dependency $i \rightarrow j$), if the graph is cyclic, objects need to be placed in a temporary place (buffer)
- primitives represented as $(r_i, o_j, v)$ indicating $r_i$ needs to transfer $o_j$ to $v$ where $v \in \{S, G, H, B_1, B_2\}$ ; start, goal, handoff, buffer1, buffer2.
- Heuristics : this cost is calculated for a particular state.  $f_{cost} = g_{cost} + h_{cost}$, $g_{cost}$ is the action steps till now. $h_{cost}$ of the state is the cost required to move all the objects to their goal. (Alg. 1) Iterate through all objects and calculate the $cost_{r_1}$, $cost_{r_2}$ and $sharedCost$.
- Three possible actions : 1. individual picknplace, one arm can move object to poses which are collision free. 2. one arm clears the goal pose, other arm moves object from start to goal pose 3. coordinated handoff for an object when goal outside one arm's workspace


*Steps of the heuristic search* :
- Initialize state, objects are present arms are empty. For this state calculate the $f_{cost}$ for this state. 
- Produce successor states  using the three possible actions. We will get multiple states.
- iterate through those possible states and calculate the cost, pick the next state as the lowest $f_{cost}$ state.
- repeat this cycle and then back track with the actions you took.
- once all objects are in goal and u have a plan, do the buffer allocation wherever required

## Key Takeaways
- they grade the state. calculate the possibilities of the next states based on a finite set of actions and then calculate a cost from that state. 

## Limitations
