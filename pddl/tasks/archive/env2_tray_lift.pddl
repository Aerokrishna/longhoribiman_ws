;; Env 2: load a tray and lift it together.
;; Each arm places the item on its side into its half of the tray, both arms go to the tray handles together
;; (sigma2), grasp them and lift the tray (sigma4). Each arm reaches only its own side, its own half of the tray and
;; its own handle.
;;
;;    pick-l        [ handle-l | tray-l  tray-r | handle-r ]        pick-r
;;      p                                                            q

(define (problem env2-tray-lift)
  (:domain bimanual-silos)
  (:objects
    left right - arm
    p q - item
    tray - tray
    home-l home-r pick-l pick-r tray-l tray-r handle-l handle-r - region)

  (:init
    (hand-at left home-l) (hand-at right home-r)
    (handempty left) (handempty right) (free left) (free right)

    (at p pick-l) (at q pick-r)
    (placeable pick-l) (placeable pick-r)

    (opening-of tray tray-l) (opening-of tray tray-r)
    (handle-of tray handle-l) (handle-of tray handle-r)

    (reachable left home-l) (reachable left pick-l) (reachable left tray-l) (reachable left handle-l)
    (reachable right home-r) (reachable right pick-r) (reachable right tray-r) (reachable right handle-r)

    (= (total-cost) 0))

  (:goal (and (in p tray) (in q tray) (lifted tray)))

  (:metric minimize (total-cost)))
