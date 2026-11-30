;; Env 1: long horizon, one sub-problem per silo. Every case is forced by reachability, not just allowed:
;;   - handover (sigma5): bar h starts where only the right arm reaches (rf) and must end where only the left arm
;;     reaches (lg). The only region both arms reach that is not inside the drawer or tray is the mid-air point
;;     `mid`. The tray is not retrievable, and the drawer interior is open only while the right arm holds the drawer.
;;   - drawer (sigma8 pull-open, sigma6 hold): cube d (left only) goes into a self-closing drawer whose handle only
;;     the right arm reaches. The right arm opens it and must keep holding while the left arm places d; letting go
;;     shuts the drawer, and the goal wants it shut.
;;   - push (sigma9): box k is too heavy to grasp and must be pushed from kz0 into the zone kz.
;;   - coordinated carry (sigma2, sigma4): cubes p (left) and q (right) go into the tray, which stands on the left
;;     (spot-l). Both arms grasp its handles, lift it, carry it to spot-r on the right and set it down there.
;;
;;          lg (h goal)    ld (d)     pick-l (p)
;;    [tray at spot-l: handle-l tray-l tray-r handle-r]   mid   [cabinet + drawer: drawer-h, drawer-in]
;;          rf (h)   spot-r (tray goal)    kz0 (k) -> kz        pick-r (q)

(define (problem env1-long-horizon)
  (:domain bimanual-silos)
  (:objects
    left right - arm
    h d p q k - item
    tray - tray
    drawer - drawer
    home-l home-r lg ld pick-l rf pick-r kz0 kz tray-l tray-r handle-l handle-r drawer-h drawer-in mid spot-l spot-r - region)

  (:init
    (hand-at left home-l) (hand-at right home-r)
    (handempty left) (handempty right) (free left) (free right)

    (at h rf) (at d ld) (at p pick-l) (at q pick-r) (at k kz0)
    (clear lg) (clear kz) (clear drawer-in)
    (placeable lg) (placeable ld) (placeable pick-l) (placeable rf) (placeable pick-r)
    (placeable kz0) (placeable kz) (placeable drawer-in)

    (heavy k) (push-path kz0 kz)
    (handover-point mid)
    (opening-of tray tray-l) (opening-of tray tray-r) (handle-of tray handle-l) (handle-of tray handle-r)
    (tray-at tray spot-l) (table-spot spot-l) (table-spot spot-r)
    (closed drawer) (self-closing drawer) (handle-of drawer drawer-h) (opens drawer drawer-in) (sealed drawer-in)

    (reachable left home-l) (reachable left lg) (reachable left ld) (reachable left pick-l)
    (reachable left tray-l) (reachable left handle-l) (reachable left drawer-in) (reachable left mid)
    (reachable right home-r) (reachable right rf) (reachable right pick-r) (reachable right kz0)
    (reachable right kz) (reachable right tray-r) (reachable right handle-r) (reachable right drawer-h)
    (reachable right mid)

    (= (total-cost) 0))

  (:goal (and (in p tray) (in q tray) (tray-at tray spot-r) (not (lifted tray)) (at h lg) (at d drawer-in) (closed drawer) (at k kz)))

  (:metric minimize (total-cost)))
