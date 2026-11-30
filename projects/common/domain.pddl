;; Skill silos of sim/skills/silos.py as PDDL operators, one task-independent domain.
;;
;; alphabi copy of pddl/domains/bimanual_silos.pddl with two changes for containers (a basket is an item that holds
;; other items and stands at a region, so `push` moves it like any item):
;;   - (container ?o) static; grasp is not allowed on a container.
;;   - release-into-container: release a held item into a container standing at the arm's region.
;;
;; Arm slots: the planner (projects/tmp) reads an action's slots from its `arm` parameters. One arm parameter takes
;; that arm's slot; two take both (bimanual silo). Each joint step is A_t = (a_left, a_right), a slot may be idle.
;;
;; Silos not written as operators:
;;   sigma2 SyncMoveTo  two move-to (sigma1) in the same joint step; the planner labels the pair sigma2.
;;   sigma6 Hold        an idle slot whose arm grips a body; the planner labels it sigma6.
;;
;; Costs are rough durations [0.5 s] from silos.py (MoveTo ~1 s, Grasp 0.6-0.8 s, Handover = sigma2 + sigma3 x2 + sigma8).

(define (domain bimanual-silos)
  (:requirements :strips :typing :negative-preconditions :equality :action-costs)

  (:types
    arm region
    item body - object          ; item: grasped whole; body: grasped at a handle region
    tray drawer - body
    support - region)                   ; a region a two-handed body can rest on (tower top, insertion site)

  (:predicates
    ;; arm state
    (hand-at ?a - arm ?r - region)
    (handempty ?a - arm)               ; holds no item and grips no body
    (free ?a - arm)                    ; grips no body, so it may move

    (holding ?a - arm ?o - item)
    (gripping ?a - arm ?b - body)
    ;; world state
    (at ?o - item ?r - region)
    (clear ?r - region)
    (in ?o - item ?t - tray)
    (lifted ?t - tray)
    (closed ?d - drawer)
    (tray-at ?t - tray ?r - region)    ; where a tray / two-handed body stands
    (sealed ?r - region)               ; inside a closed drawer
    ;; static, from the scene (IK, geometry)
    (reachable ?a - arm ?r - region)
    (placeable ?r - region)            ; a surface an item can rest on (not a mid-air point)
    (handover-point ?r - region)
    (opening-of ?t - tray ?r - region) ; release over ?r drops the item into ?t
    (retrievable ?t - tray)            ; items can be taken back out (not a deep bin)
    (handle-of ?b - body ?r - region)
    (opens ?d - drawer ?r - region)
    (self-closing ?d - drawer)
    (push-path ?from ?to - region)
    (heavy ?o - item)                  ; too heavy to grasp with one hand: push it
    (insertion-site ?r - region)
    (table-spot ?r - region)                 ; a free table spot a tray / two-handed body can be set down on
    (rests-on ?r - region ?s1 ?s2 ?s3 ?s4 - support) ; set down at ?r, the body rests on what stands at s1..s4
    (stacks-on ?r ?below - region)     ; an item put at ?r stands on the item at ?below
    (container ?o - item))             ; holds other items (in); pushed, never grasped

  (:functions (total-cost) - number)

  ;; sigma1 MoveTo
  (:action move-to
    :parameters (?a - arm ?from ?to - region)
    :precondition (and (hand-at ?a ?from) (reachable ?a ?to) (free ?a) (not (= ?from ?to)))
    :effect (and (hand-at ?a ?to) (not (hand-at ?a ?from)) (increase (total-cost) 2)))

  ;; sigma3 Grasp (close) on an item
  (:action grasp
    :parameters (?a - arm ?o - item ?r - region)
    :precondition (and (hand-at ?a ?r) (at ?o ?r) (handempty ?a) (not (sealed ?r)) (not (heavy ?o))
                       (not (container ?o)))
    :effect (and (holding ?a ?o) (not (handempty ?a)) (not (at ?o ?r)) (clear ?r) (increase (total-cost) 1)))

  ;; sigma3 Grasp (open): place the item on a surface
  (:action release
    :parameters (?a - arm ?o - item ?r - region)
    :precondition (and (holding ?a ?o) (hand-at ?a ?r) (clear ?r) (placeable ?r) (not (sealed ?r)))
    :effect (and (at ?o ?r) (not (clear ?r)) (handempty ?a) (not (holding ?a ?o)) (increase (total-cost) 1)))

  ;; sigma3 Grasp (open) over a tray: the item lands in it
  (:action release-into
    :parameters (?a - arm ?o - item ?t - tray ?r - region)
    :precondition (and (holding ?a ?o) (hand-at ?a ?r) (opening-of ?t ?r) (not (lifted ?t)))
    :effect (and (in ?o ?t) (handempty ?a) (not (holding ?a ?o)) (increase (total-cost) 1)))

  ;; sigma3 Grasp (open) over a container standing at the arm's region: the item lands in it
  (:action release-into-container
    :parameters (?a - arm ?o - item ?c - item ?r - region)
    :precondition (and (holding ?a ?o) (hand-at ?a ?r) (at ?c ?r) (container ?c))
    :effect (and (in ?o ?c) (handempty ?a) (not (holding ?a ?o)) (increase (total-cost) 1)))

  ;; sigma3 Grasp (close) on an item in a tray
  (:action grasp-from
    :parameters (?a - arm ?o - item ?t - tray ?r - region)
    :precondition (and (hand-at ?a ?r) (in ?o ?t) (opening-of ?t ?r) (retrievable ?t) (handempty ?a)
                       (not (lifted ?t)))
    :effect (and (holding ?a ?o) (not (handempty ?a)) (not (in ?o ?t)) (increase (total-cost) 1)))

  ;; sigma3 Grasp (close) on a body's handle; the arm stays attached until it lets go
  (:action grasp-handle
    :parameters (?a - arm ?b - body ?r - region)
    :precondition (and (hand-at ?a ?r) (handle-of ?b ?r) (handempty ?a))
    :effect (and (gripping ?a ?b) (not (handempty ?a)) (not (free ?a)) (increase (total-cost) 1)))

  ;; sigma3 Grasp (open) on a drawer handle that stays put
  (:action release-handle
    :parameters (?a - arm ?d - drawer)
    :precondition (and (gripping ?a ?d) (not (self-closing ?d)))
    :effect (and (handempty ?a) (free ?a) (not (gripping ?a ?d)) (increase (total-cost) 1)))

  ;; sigma3 Grasp (open) on a tray handle; a lifted tray cannot be let go of
  (:action release-tray-handle
    :parameters (?a - arm ?t - tray)
    :precondition (and (gripping ?a ?t) (not (lifted ?t)))
    :effect (and (handempty ?a) (free ?a) (not (gripping ?a ?t)) (increase (total-cost) 1)))

  ;; sigma3 Grasp (open) on a self-closing drawer: it shuts again
  (:action release-handle-closing
    :parameters (?a - arm ?d - drawer ?in - region)
    :precondition (and (gripping ?a ?d) (self-closing ?d) (opens ?d ?in))
    :effect (and (handempty ?a) (free ?a) (not (gripping ?a ?d))
                 (closed ?d) (sealed ?in) (increase (total-cost) 1)))

  ;; sigma8 TcpMove along the drawer slide
  (:action pull-open
    :parameters (?a - arm ?d - drawer ?in - region)
    :precondition (and (gripping ?a ?d) (closed ?d) (opens ?d ?in))
    :effect (and (not (closed ?d)) (not (sealed ?in)) (increase (total-cost) 2)))

  ;; sigma4 SpatialSync: lift a tray held at both handles
  (:action lift
    :parameters (?l ?r - arm ?t - tray)
    :precondition (and (gripping ?l ?t) (gripping ?r ?t) (not (= ?l ?r)) (not (lifted ?t)))
    :effect (and (lifted ?t) (increase (total-cost) 2)))

  ;; sigma4 SpatialSync: put a lifted tray back down
  (:action lower
    :parameters (?l ?r - arm ?t - tray)
    :precondition (and (gripping ?l ?t) (gripping ?r ?t) (not (= ?l ?r)) (lifted ?t))
    :effect (and (not (lifted ?t)) (increase (total-cost) 2)))

  ;; sigma4 SpatialSync: carry a lifted tray (or any two-handed body) to a free table spot
  (:action carry
    :parameters (?l ?r - arm ?t - tray ?from ?to - region)
    :precondition (and (table-spot ?to) (gripping ?l ?t) (gripping ?r ?t) (not (= ?l ?r)) (lifted ?t)
                       (tray-at ?t ?from) (not (= ?from ?to)))
    :effect (and (tray-at ?t ?to) (not (tray-at ?t ?from)) (increase (total-cost) 3)))

  ;; sigma4 SpatialSync: carry a lifted two-handed body over the items standing at its supports (a bridge on two
  ;; towers, a lid on inserted pegs). Fewer than four supports: repeat one.
  (:action carry-onto
    :parameters (?l ?r - arm ?t - tray ?from ?to - region ?s1 ?s2 ?s3 ?s4 - support)
    :precondition (and (rests-on ?to ?s1 ?s2 ?s3 ?s4) (gripping ?l ?t) (gripping ?r ?t) (not (= ?l ?r))
                       (lifted ?t) (tray-at ?t ?from) (not (= ?from ?to))
                       (not (clear ?s1)) (not (clear ?s2)) (not (clear ?s3)) (not (clear ?s4)))
    :effect (and (tray-at ?t ?to) (not (tray-at ?t ?from)) (increase (total-cost) 3)))

  ;; sigma3 Grasp (open): put the held item on top of the item standing at ?below
  (:action stack
    :parameters (?a - arm ?o - item ?r ?below - region)
    :precondition (and (stacks-on ?r ?below) (holding ?a ?o) (hand-at ?a ?r) (clear ?r) (not (clear ?below)))
    :effect (and (at ?o ?r) (not (clear ?r)) (handempty ?a) (not (holding ?a ?o)) (increase (total-cost) 1)))

  ;; sigma5 Handover at a mid-air point both hands are already at (sigma2 brings them there)
  (:action handover
    :parameters (?g ?rc - arm ?o - item ?p - region)
    :precondition (and (holding ?g ?o) (handempty ?rc) (hand-at ?g ?p) (hand-at ?rc ?p)
                       (handover-point ?p) (not (= ?g ?rc)))
    :effect (and (holding ?rc ?o) (not (handempty ?rc)) (handempty ?g) (not (holding ?g ?o))
                 (increase (total-cost) 3)))

  ;; sigma7 Insert the held item at an insertion site
  (:action insert
    :parameters (?a - arm ?o - item ?r - region)
    :precondition (and (holding ?a ?o) (hand-at ?a ?r) (insertion-site ?r) (clear ?r))
    :effect (and (at ?o ?r) (not (clear ?r)) (handempty ?a) (not (holding ?a ?o)) (increase (total-cost) 2)))

  ;; sigma9 Push an item along a path without grasping it
  (:action push
    :parameters (?a - arm ?o - item ?from ?to - region)
    :precondition (and (handempty ?a) (hand-at ?a ?from) (at ?o ?from) (push-path ?from ?to)
                       (reachable ?a ?to) (clear ?to))
    :effect (and (at ?o ?to) (not (at ?o ?from)) (clear ?from) (not (clear ?to))
                 (hand-at ?a ?to) (not (hand-at ?a ?from)) (increase (total-cost) 3))))
