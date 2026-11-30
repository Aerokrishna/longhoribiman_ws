;; Env 3: optimality test.
;; Five items go into a bin between the arms, one item crosses from the right to a left-only goal slot.
;;   - load balancing: c1-c3 lie in the middle, reachable by both arms. A planner that counts actions sees every
;;     split between the arms as equal; minimizing joint steps must split the work.
;;   - route choice: x (right-only start, left-only goal) can go by handover at `mid` (sigma5, one bimanual step) or
;;     be put down on the shared `shelf` and picked up by the left arm. On its own the handover is one step shorter,
;;     but the shelf route frees the right arm sooner; which wins depends on the rest of the plan and the objective.
;;   - y sits on the far left, reachable only by the left arm.
;;   - the bin is deep (not retrievable): what goes in stays in, so it cannot serve as a transfer surface for x.
;;
;;    lf  lg        m1 m2 m3   shelf  mid        rf
;;    y   .         c1 c2 c3     .   (air)       x
;;               [ bin-l   bin   bin-r ]

(define (problem env3-optimality)
  (:domain bimanual-silos)
  (:objects
    left right - arm
    c1 c2 c3 x y - item
    bin - tray
    home-l home-r lf lg m1 m2 m3 shelf mid rf bin-l bin-r - region)

  (:init
    (hand-at left home-l) (hand-at right home-r)
    (handempty left) (handempty right) (free left) (free right)

    (at y lf) (at c1 m1) (at c2 m2) (at c3 m3) (at x rf)
    (clear lg) (clear shelf)

    (placeable lf) (placeable lg) (placeable m1) (placeable m2) (placeable m3) (placeable shelf)
    (placeable rf)
    (handover-point mid)
    (opening-of bin bin-l) (opening-of bin bin-r)

    (reachable left home-l) (reachable left lf) (reachable left lg) (reachable left bin-l)
    (reachable right home-r) (reachable right rf) (reachable right bin-r)
    (reachable left m1) (reachable left m2) (reachable left m3)
    (reachable right m1) (reachable right m2) (reachable right m3)
    (reachable left shelf) (reachable right shelf) (reachable left mid) (reachable right mid)

    (= (total-cost) 0))

  (:goal (and (in c1 bin) (in c2 bin) (in c3 bin) (in y bin) (at x lg)))

  (:metric minimize (total-cost)))
