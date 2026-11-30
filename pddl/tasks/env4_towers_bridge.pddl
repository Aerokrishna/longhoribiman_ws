;; Env 4: two towers and a bridge.
;; The left arm builds a three-block tower at tl1-tl3 from the blocks on its side (l1-l3), the right arm builds one
;; at tr1-tr3 (r1-r3); only that arm reaches its blocks and its tower. Blocks go on in order: tl2 needs a block at
;; tl1 (`stack`). Then both arms grasp the two handles of a long plank (two-handed body `bridge`), lift it, carry it
;; over the towers and set it down on their tops (`carry-onto`: only possible once both towers are complete).
;; The towers can be built in parallel; the bridge needs both arms at once.
;;
;;    left  (y = +0.45):   sl1 (l1)  sl2 (l2)  sl3 (l3)          tower tl1 < tl2 < tl3   (y = +0.16)
;;    front (y = 0):       spot-b (bridge, handles hb-l / hb-r)         top: `top` over tl3 and tr3
;;    right (y = -0.45):   sr1 (r1)  sr2 (r2)  sr3 (r3)          tower tr1 < tr2 < tr3   (y = -0.16)

(define (problem env4-towers-bridge)
  (:domain bimanual-silos)
  (:objects
    left right - arm
    l1 l2 l3 r1 r2 r3 - item
    bridge - tray
    home-l home-r sl1 sl2 sl3 sr1 sr2 sr3 tl1 tl2 tr1 tr2 hb-l hb-r spot-b top - region
    tl3 tr3 - support)

  (:init
    (hand-at left home-l) (hand-at right home-r)
    (handempty left) (handempty right) (free left) (free right)

    (at l1 sl1) (at l2 sl2) (at l3 sl3) (at r1 sr1) (at r2 sr2) (at r3 sr3)
    (clear tl1) (clear tl2) (clear tl3) (clear tr1) (clear tr2) (clear tr3)
    (placeable sl1) (placeable sl2) (placeable sl3) (placeable sr1) (placeable sr2) (placeable sr3)
    (placeable tl1) (placeable tr1)
    (stacks-on tl2 tl1) (stacks-on tl3 tl2) (stacks-on tr2 tr1) (stacks-on tr3 tr2)

    (handle-of bridge hb-l) (handle-of bridge hb-r)
    (tray-at bridge spot-b) (table-spot spot-b) (rests-on top tl3 tr3 tl3 tr3)

    (reachable left home-l) (reachable left sl1) (reachable left sl2) (reachable left sl3)
    (reachable left tl1) (reachable left tl2) (reachable left tl3) (reachable left hb-l)
    (reachable right home-r) (reachable right sr1) (reachable right sr2) (reachable right sr3)
    (reachable right tr1) (reachable right tr2) (reachable right tr3) (reachable right hb-r)

    (= (total-cost) 0))

  (:goal (and (at l1 tl1) (at l2 tl2) (at l3 tl3) (at r1 tr1) (at r2 tr2) (at r3 tr3)
              (tray-at bridge top) (not (lifted bridge))))

  (:metric minimize (total-cost)))
