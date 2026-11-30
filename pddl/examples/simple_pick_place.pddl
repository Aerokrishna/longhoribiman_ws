;; One arm picks a box at `start` and places it at `target`.
(define (problem simple-pick-place)
  (:domain bimanual-silos)
  (:objects
    arm1 - arm
    box - item
    start target - region)
  (:init
    (hand-at arm1 start) (handempty arm1) (free arm1)
    (at box start) (clear target)
    (placeable start) (placeable target)
    (reachable arm1 start) (reachable arm1 target))
  (:goal (at box target)))
