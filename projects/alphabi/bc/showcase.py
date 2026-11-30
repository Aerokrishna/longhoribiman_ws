#!/usr/bin/env python
"""What the trained policy does: rollouts on every evaluation task, the CP-SAT plan of the same task, silo usage
of both, and example sequences. Writes out/<run>/showcase.json and out/<run>/SHOWCASE.md.

    python bc/showcase.py --run v0
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import Pool

import torch

import train as TR
import model as Mo
import planner as Pl
from net import Net

SPLITS = ["val", "more", "combo", "module"]
SILOS = ["σ1", "σ2", "σ3", "σ4", "σ5", "σ6", "σ7", "σ9"]


def labelled(M, s, step) -> list[tuple[str, str]]:
    """(silo, action) per arm slot, left first: two moves = σ2; an idle arm gripping a tray / drawer = σ6 hold."""
    acts = sorted(step, key=lambda x: M.arms.index(x.arms[0]))
    sync = len(acts) == 2 and all(x.kind == "move" for x in acts)
    out = [("σ2" if sync else x.silo(M), str(x)) for x in acts]
    busy = {a for x in acts for a in x.arms}
    out += [("σ6", f"hold({a}, {s.hold[a]})") for a in M.arms
            if a not in busy and s.hold[a] is not None and s.hold[a] not in M.items]
    return out


def labels(M, s, step) -> list[str]:
    return [l for l, _ in labelled(M, s, step)]


def fmt_step(M, s, step) -> str:
    return "  ‖  ".join(f"{l} {a}" for l, a in labelled(M, s, step))


def run_policy(net, rec) -> dict:
    M, st = TR.task_model(rec)
    s, seq, sil = M.init, [], Counter()
    limit = 2 * rec["T"] + 10
    while not Mo.goal_holds(M, s) and len(seq) < limit:
        y = TR.act(net, M, st, s)
        if y is None:
            break
        seq.append(fmt_step(M, s, y))
        sil.update(labels(M, s, y))
        s = Mo.apply_step(M, s, y)
    return {"success": Mo.goal_holds(M, s), "steps": len(seq), "seq": seq, "silos": dict(sil)}


def run_teacher(rec) -> dict:
    M, _ = TR.task_model(rec)
    r = Pl.plan(M, budget=60)
    s, seq, sil = M.init, [], Counter()
    for step in r.plan or []:
        seq.append(fmt_step(M, s, step))
        sil.update(labels(M, s, step))
        s = Mo.apply_step(M, s, step)
    return {"steps": len(seq), "seq": seq, "silos": dict(sil)}


PICKS = [  # (task, what it shows)
    ("r3-50022", "rearrange 3 items across the table: three handovers (σ5) while the other arm works in parallel"),
    ("rh-50009", "rearrange + an item too heavy to grasp: pushed (σ9) in parallel with a pick-and-place"),
    ("rb-50006", "rearrange + basket: the basket is pushed to the shared zone (σ9), items dropped into it"),
    ("r4-50012", "4 items, all moves synchronous (σ2): the two arms split the work evenly"),
    ("r6-60006", "6 items (training had at most 4): optimal 24 steps"),
    ("t3-60000", "3 items into a tray, then a bimanual lift (σ4); the first arm holds the tray (σ6) while the other finishes"),
    ("rb4-60012", "4 items + 2 baskets (more than in training): optimal"),
    ("rbht-70008", "unseen combination (rearrange + basket + heavy + tray): every module, optimal"),
    ("rbht-70001", "FAILURE, unseen combination: an item put on the basket's spot instead of into the basket, then a lift/lower loop"),
    ("rd-80009", "FAILURE, held-out drawer: the policy never opens the drawer and moves around"),
]


def markdown(run: str):
    D = {r["task"]: r for r in json.loads((TR.OUT / run / "showcase.json").read_text())}
    allrows = list(D.values())
    L = [f"# BC policy {run}: what it does", "",
         "Greedy rollouts of the trained policy (closed loop, one joint step per call, ~5 ms per decision) in the "
         "minimal-model simulator, next to the CP-SAT optimal plan of the same task. `‖` separates the two arms' "
         "actions in one joint step. σ2 = two moves in the same step, σ6 = an arm gripping a tray / drawer while the "
         "other acts. Data and model: [README.md](README.md).", ""]
    L += ["## What it can do", "", "| Split | Family | Policy success | Steps vs optimal (successes) |", "|---|---|---|---|"]
    fams = {}
    for r in allrows:
        fams.setdefault((r["split"], r["family"]), []).append(r)
    names = {"r2": "rearrange 2", "r3": "rearrange 3", "r4": "rearrange 4", "rb": "rearrange 2 + basket",
             "rh": "rearrange 2 + heavy", "r6": "rearrange 6", "r8": "rearrange 8", "rb4": "rearrange 4 + 2 baskets",
             "t3": "tray with 3 items", "rbht": "rearrange + basket + heavy + tray", "rd": "rearrange + drawer",
             "td": "tray + drawer"}
    for (sp, f), rows in fams.items():
        ok = [r for r in rows if r["policy"]["success"]]
        ratio = (sum(r["policy"]["steps"] for r in ok) / sum(r["teacher"]["steps"] for r in ok) - 1) if ok else None
        L.append(f"| {sp} | {names.get(f, f)} | {len(ok)}/{len(rows)} | "
                 f"{'-' if ratio is None else f'+{100 * ratio:.1f} %'} |")
    L += ["", "## Skill (silo) usage", "",
          "Counts over the successful rollouts, policy / CP-SAT plan of the same tasks, and over all training labels "
          "(each optimal step weighted 1/number of optimal steps).", "",
          "| Silo | " + " | ".join(f"{sp} (policy / CP-SAT)" for sp in ("val", "more", "combo")) + " | training labels |",
          "|---|" + "---|" * 4]
    train_c = Counter()
    for line in (TR.DATA / "train.jsonl").read_text().splitlines():
        for st in json.loads(line)["states"]:
            for step in st["labels"]:
                kinds = [a[0] for a in step]
                if len(kinds) == 2 and all(k == "move" for k in kinds):
                    train_c["σ2"] += 2 / len(st["labels"])
                    continue
                for k in kinds:
                    train_c[{"move": "σ1", "joint": "σ1", "grasp": "σ3", "release": "σ3", "letgo": "σ3",
                             "carry": "σ4", "handover": "σ5", "push": "σ9"}[k]] += 1 / len(st["labels"])
    use = {}
    for sp in ("val", "more", "combo"):
        ok = [r for r in allrows if r["split"] == sp and r["policy"]["success"]]
        use[sp] = (Counter(), Counter())
        for r in ok:
            use[sp][0].update(r["policy"]["silos"])
            use[sp][1].update(r["teacher"]["silos"])
    names_s = {"σ1": "moveTo", "σ2": "syncMoveTo", "σ3": "grasp / release", "σ4": "spatialSync (lift)",
               "σ5": "handover", "σ6": "hold", "σ7": "insert", "σ9": "push"}
    for sil in SILOS:
        L.append(f"| {sil} {names_s[sil]} | " + " | ".join(f"{use[sp][0][sil]} / {use[sp][1][sil]}"
                                                            for sp in ("val", "more", "combo"))
                 + f" | {round(train_c[sil]) if sil not in ('σ6', 'σ7') else '-'} |")
    L += ["", "## Ten sequences", ""]
    for i, (task, what) in enumerate(PICKS, 1):
        r = D[task]
        p, t = r["policy"], r["teacher"]
        L += [f"### {i}. `{task}` ({r['split']}): {what}", "",
              f"Policy: **{'success' if p['success'] else 'failure'}**, {p['steps']} steps; optimal (CP-SAT) "
              f"{t['steps']} steps.", ""]
        show = p["seq"] if p["success"] else p["seq"][:t["steps"] + 6]
        L += ["```"] + [f"{k:>2}: {s}" for k, s in enumerate(show)]
        if not p["success"]:
            L.append(f"    … loops until the step limit ({p['steps']} steps)")
        L += ["```", ""]
        if not p["success"]:
            L += ["CP-SAT plan:", "", "```"] + [f"{k:>2}: {s}" for k, s in enumerate(t["seq"])] + ["```", ""]
    (TR.TK.HERE / f"SHOWCASE_{run}.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v0")
    ap.add_argument("--md-only", action="store_true")
    ap.add_argument("--tasks", type=int, default=60)
    ap.add_argument("-j", "--jobs", type=int, default=10)
    args = ap.parse_args()
    if args.md_only:
        markdown(args.run)
        return
    torch.set_num_threads(1)
    net = Net()
    net.load_state_dict(torch.load(TR.OUT / args.run / "model.pt"))
    net.eval()
    recs = [(sp, r) for sp in SPLITS for r in TR.load_tasks(sp)[:args.tasks]]
    with Pool(args.jobs) as pool:
        teach = pool.map(run_teacher, [r for _, r in recs])
    out = []
    for (sp, r), t in zip(recs, teach):
        p = run_policy(net, r)
        out.append({"split": sp, "task": r["task"], "family": r["family"], "items": r["items"], "T": r["T"],
                    "policy": p, "teacher": t})
        print(f"{sp:<7} {r['task']:<12} T {r['T']:>2}  policy {'ok ' if p['success'] else 'FAIL'} {p['steps']:>2}",
              flush=True)
    (TR.OUT / args.run / "showcase.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    markdown(args.run)


if __name__ == "__main__":
    main()
