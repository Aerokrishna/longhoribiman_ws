;; Env 5 (MAPLE T1, projects/maple): env 4 with b-l at y = 0.60, out of the right arm's reach. Env 4: put a bar into a basket that may be moved (projects/alphabi; domain projects/alphabi/domain.pddl).
;; The bar x starts where only the right arm reaches. The basket is a container item: it stands at a table region,
;; is pushed (sigma9) like any item and is never grasped. b-r is right-only, b-l left-only, bm reachable by both, and
;; the basket can be pushed from either side into bm. Nominally the right arm carries x to the basket at b-r. If the
;; basket is moved to b-l mid-task, the replanner must choose: the left arm pushes it to bm (sigma9), or the bar is
;; handed over at `mid` (sigma5) and the left arm drops it in. md, a table region under mid that both arms reach, is
;; a third route (put the bar down, the other arm picks it up) and where a failed handover drops the bar.
;;
;;              b-l          bm          b-r
;;           (left only)   (both)    (right only)
;;                       md / mid (air)             xr (x, right only)

(define (problem env5-basket-relay)
  (:domain bimanual-silos)
  (:objects
    left right - arm
    x basket - item
    home-l home-r xr b-l bm b-r md mid - region)

  (:init
    (hand-at left home-l) (hand-at right home-r)
    (handempty left) (handempty right) (free left) (free right)

    (at x xr) (at basket b-r)
    (clear b-l) (clear bm) (clear md)
    (placeable xr) (placeable b-l) (placeable bm) (placeable b-r) (placeable md)
    (container basket)
    (push-path b-l bm) (push-path b-r bm)
    (handover-point mid)

    (reachable left home-l) (reachable left b-l) (reachable left bm) (reachable left mid) (reachable left md)
    (reachable right home-r) (reachable right xr) (reachable right b-r) (reachable right bm) (reachable right mid) (reachable right md)

    (= (total-cost) 0))

  (:goal (and (in x basket)))

  (:metric minimize (total-cost)))
