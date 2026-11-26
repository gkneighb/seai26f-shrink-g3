import sys
import json

import numpy as np

from ask1 import load, rank, goal_indexes, to_float
from ask2 import feature_indexes, guess


def goal_values(header, rows, n, gi):
    """Actual goals for row n, or random-forest guesses if missing."""
    vals = [to_float(rows[n][i]) if i < len(rows[n]) else None for i in gi]
    if all(v is not None for v in vals):
        return vals, False
    _, g = guess(header, rows, {n})
    return [g[n][header[i]] for i in gi], True


def distance(vals, lo, hi):
    norm = [(v - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
            for k, v in enumerate(vals)]
    return (sum(x * x for x in norm) / len(norm)) ** 0.5


def analyse(header, rows, a, b):
    gi = goal_indexes(header)
    _, scored = rank(header, rows)
    allv = [s[2] for s in scored]
    lo = [min(v[k] for v in allv) for k in range(len(gi))]
    hi = [max(v[k] for v in allv) for k in range(len(gi))]
    va, ga = goal_values(header, rows, a, gi)
    vb, gb = goal_values(header, rows, b, gi)
    da, db = distance(va, lo, hi), distance(vb, lo, hi)
    better = "a" if da <= db else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    wv, lv = (va, vb) if better == "a" else (vb, va)

    # feature importance: correlation with distance-to-ideal over all costed plans
    idx = [s[1] for s in scored]
    d = np.array([s[0] for s in scored])
    reasons = []
    cands = []
    for ci in feature_indexes(header):
        col = np.array([(to_float(rows[n][ci]) if ci < len(rows[n]) else None) for n in idx],
                       dtype=object)
        ok = np.array([x is not None for x in col])
        if ok.sum() < 10:
            continue
        x = np.array([float(t) for t in col[ok]])
        if np.std(x) == 0 or np.std(d[ok]) == 0:
            continue
        c = float(np.corrcoef(x, d[ok])[0, 1])
        xw = to_float(rows[win][ci]) if ci < len(rows[win]) else None
        xl = to_float(rows[lose][ci]) if ci < len(rows[lose]) else None
        if xw is None or xl is None or xw == xl:
            continue
        if (xw - xl) * c < 0 and abs(c) >= 0.05:  # winner's value is on the favourable side
            cands.append((abs(c) * abs(xw - xl) / np.std(x), ci, c))
    cands.sort(key=lambda t: -t[0])
    return dict(better=better, da=da, db=db, va=va, vb=vb, ga=ga, gb=gb,
                gi=gi, cands=cands[:5], win=win, lose=lose, wv=wv, lv=lv)


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    r = analyse(header, rows, a, b)
    better = r["better"]
    name = {"a": a, "b": b}
    print(f"Plan A = row {a}, plan B = row {b}.")
    print(f"Distance to ideal (normalised EFFORT, MONTHS, DEFECTS, RISKS; lower is better): "
          f"A={r['da']:.4f}{' (guessed goals)' if r['ga'] else ''}, "
          f"B={r['db']:.4f}{' (guessed goals)' if r['gb'] else ''}.")
    if better == "a":
        print("The data supports backing plan A.")
    else:
        print(f"The data does NOT support plan A: plan B (row {b}) comes out better.")
    reasons = []
    win, lose = r["win"], r["lose"]
    print(f"Outcome reasons (plan {better.upper()} vs the other):")
    for k, i in enumerate(r["gi"]):
        if r["wv"][k] < r["lv"][k]:
            print(f"  - {header[i]} is lower for plan {better.upper()}: "
                  f"{r['wv'][k]:g} against {r['lv'][k]:g}.")
            ra = rows[a][i] if rows[a][i].strip() not in ("", "?") else f"{r['va'][k]:g}"
            rb = rows[b][i] if rows[b][i].strip() not in ("", "?") else f"{r['vb'][k]:g}"
            reasons.append({"column": header[i], "a": ra, "b": rb})
    print("Input reasons (settings that, across all past plans, go with better outcomes):")
    for s, ci, c in r["cands"]:
        direction = "higher" if c < 0 else "lower"
        print(f"  - {header[ci]}: plan {better.upper()} has {rows[win][ci]} vs {rows[lose][ci]}; "
              f"{direction} values tend to give better plans overall.")
        reasons.append({"column": header[ci], "a": rows[a][ci], "b": rows[b][ci]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
