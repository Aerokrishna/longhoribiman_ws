"""Train / test splits of the generated tasks.

    train, val   quota families with fixed category shares, at most 5 movable objects
    single       every single-module family (drawer, jar, stack, ...), for per-type results
    more         mixes with 6-8 movable objects
    combo        mixes of 4-5 modules (training has at most 3)
    newtype      a container type never seen in training (generator.HELD_OUT: each joint and each kind is seen in
                 training, these pairs are not)
    nested       a filled, closed small container that must go into a big articulated one (never in training)
"""
from __future__ import annotations

import generator as G

# Training set: solved tasks per quota family (generator.QUOTA). 6,000 tasks:
# 25% rearrangement, 25% articulated, 20% assembly, 20% two categories, 10% all three.
QUOTA = {"q-r": 1500, "q-a": 1500, "q-s": 1200, "q-ra": 400, "q-rs": 400, "q-as": 400, "q-ras": 600}
SINGLE = ["items", "stack", "carry", "heavy", "drawer", "door", "jar", "bin", "tray", "asm-fixed", "asm-held",
          "asm-fixture"]
SPLITS = {            # name: ({family: number of solved tasks}, first seed)
    "train": (QUOTA, 0),
    "val": ({f: n // 10 for f, n in QUOTA.items()}, 500_000),
    "single": ({f: 20 for f in SINGLE}, 550_000),
    "more": ({"mix-more": 100}, 600_000),
    "combo": ({"mix-combo": 100}, 700_000),
    "newtype": ({"mix-newtype": 100}, 800_000),
    "nested": ({"nested": 100}, 900_000),
    # overnight round: blocking types the quota families never create, and large tasks (CP-SAT plans, no proof)
    "unlock_train": ({"u-takeout": 800, "u-cover": 700, "u-room": 700, "u-mix": 800}, 4_000_000),
    "large_train": ({"mix-more": 750, "mix-large": 750}, 2_500_000),
    # round 6: precedence / bottleneck structures (generator.STRUCT; the stress set's larger sizes are held out)
    "struct_train": ({"s-transfer": 600, "s-swap": 300, "s-chain": 400, "s-capacity": 300, "s-multigate": 200,
                      "s-sided": 400}, 6_000_000),
}
