#!/usr/bin/env python
"""Report of one coord_loop.py run: the gate decisions, the policy alone per network (eval scenes), the search per
round (train scenes); makespan relative to the first network on the episodes both solve.

    python coord_report.py out/coord_gen
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else "out/coord_gen")
if not D.is_absolute():
    D = Path(__file__).resolve().parent / D


def rows(f: Path) -> list:
    return [r for r in json.loads(f.read_text()) if "error" not in r] if f.exists() else []


def line(name, rs, ref=None):
    ok = [r for r in rs if r["ok"]]
    ms = np.mean([r["makespan"] for r in ok]) if ok else float("nan")
    it = np.mean([r["interaction"] for r in rs]) if rs else float("nan")
    rel = ""
    if ref is not None:
        a = {(r["env"], r["seed"]): r for r in ref if r["ok"]}
        both = [(a[(r["env"], r["seed"])], r) for r in ok if (r["env"], r["seed"]) in a]
        if both:
            rel = f"{100 * (np.mean([b['makespan'] for _, b in both]) / np.mean([x['makespan'] for x, _ in both]) - 1):+6.1f}% ({len(both)})"
    print(f"   {name:<28} success {len(ok):>3}/{len(rs):<3}  makespan {ms:6.1f} s  interaction {it:5.2f}  {rel}")


st = json.loads((D / "state.json").read_text()) if (D / "state.json").exists() else {}
print(f"== {D.name}: current {st.get('current')}")
for h in st.get("history", []):
    print(f"   round {h['round']} ({h['mode']}): search {h['search_success']}/{h['search_episodes']} solved, "
          f"{h['search_makespan']} s;  {h['candidate']} {'ACCEPTED' if h['accepted'] else 'rejected'} vs {h['against']}: "
          f"success {h['success_cand']} vs {h['success_cur']}, cost {h['cost_cand']} vs {h['cost_cur']} ({h['change_pct']}%)")
if "final" in st:
    f = st["final"]
    print(f"   final {f['network']} vs {f['vs']}: success {f['success_cand']} vs {f['success_cur']} of {f['episodes']}, "
          f"cost {f['cost_cand']} vs {f['cost_cur']} ({f['change_pct']}%)")
evals = sorted(D.glob("eval_*/summary_eval.json"), key=lambda p: p.stat().st_mtime)
print("\n   policy alone, eval scenes (relative makespan vs the first network, on episodes both solve)")
ref = rows(evals[0]) if evals else None
for f in evals:
    line(f.parent.name[5:], rows(f), ref)
print("\n   search per round, train scenes")
for f in sorted(D.glob("r*/summary_*.json"), key=lambda p: int(p.parent.name[1:])):
    line(f"{f.parent.name} {f.stem[8:]}", rows(f))
