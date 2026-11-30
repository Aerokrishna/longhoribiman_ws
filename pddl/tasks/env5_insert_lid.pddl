;; Env 5: four insertions, then a lid on top.
;; A fixed board in the middle has four square holes h1-h4: h1, h3 on its left half (left arm only), h2, h4 on its
;; right half (right arm only). Pegs p1, p2 stand on the left (left arm only), p3 on the right (right arm only) and
;; p4 in the middle slot ms (both arms). Each peg goes into its hole by sigma7 `insert`. The board is fixed, so no
;; arm has to hold it. When all four pegs are in, both arms grasp the lid's two handles, lift it, carry it over the
;; board and set it down on the peg tops (`carry-onto` needs all four holes filled).
;;
;;    left  (y = +0.42):   sp1 (p1)   sp2 (p2)
;;    board (x = 0.60):    h1 (+y)  h2 (-y)      front row
;;                         h3 (+y)  h4 (-y)      back row          ms (p4, both arms, y = 0, in front)
;;    lid at spot-lid (front, handles hl-l / hl-r)  ->  `cover` over h1-h4
;;    right (y = -0.42):   sp3 (p3)

(define (problem env5-insert-lid)
  (:domain bimanual-silos)
  (:objects
    left right - arm
    p1 p2 p3 p4 - item
    lid - tray
    home-l home-r sp1 sp2 sp3 ms hl-l hl-r spot-lid cover - region
    h1 h2 h3 h4 - support)

  (:init
    (hand-at left home-l) (hand-at right home-r)
    (handempty left) (handempty right) (free left) (free right)

    (at p1 sp1) (at p2 sp2) (at p3 sp3) (at p4 ms)
    (clear h1) (clear h2) (clear h3) (clear h4)
    (placeable sp1) (placeable sp2) (placeable sp3) (placeable ms)
    (insertion-site h1) (insertion-site h2) (insertion-site h3) (insertion-site h4)

    (handle-of lid hl-l) (handle-of lid hl-r)
    (tray-at lid spot-lid) (table-spot spot-lid) (rests-on cover h1 h2 h3 h4)

    (reachable left home-l) (reachable left sp1) (reachable left sp2) (reachable left ms)
    (reachable left h1) (reachable left h3) (reachable left hl-l)
    (reachable right home-r) (reachable right sp3) (reachable right ms)
    (reachable right h2) (reachable right h4) (reachable right hl-r)

    (= (total-cost) 0))

  (:goal (and (at p1 h1) (at p2 h3) (at p3 h2) (at p4 h4) (tray-at lid cover) (not (lifted lid))))

  (:metric minimize (total-cost)))
