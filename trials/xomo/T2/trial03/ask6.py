import sys
import json
import math

from ask1 import load, goal_columns, score_rows
from ask2 import feature_columns, cell, is_missing


def dist_map(header, rows):
    """Distance to ideal per row (lower is better), over rows with all goals."""
    return {n: s for s, n in score_rows(header, rows)}


def partial_distance(header, rows, n):
    """Fallback for a row with missing goals: use the goals it has."""
    goals = goal_columns(header)
    tot, cnt = 0.0, 0
    for i, _, sign in goals:
        vals = []
        for r in rows:
            try:
                vals.append(float(cell(r, i)))
            except ValueError:
                pass
        try:
            x = float(cell(rows[n], i))
        except ValueError:
            continue
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        z = (x - lo) / (hi - lo) if hi > lo else 0.0
        if sign > 0:
            z = 1 - z
        tot += z * z
        cnt += 1
    return math.sqrt(tot / cnt) if cnt else 1.0


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def explain(header, rows, a, b):
    dm = dist_map(header, rows)
    da = dm[a] if a in dm else partial_distance(header, rows, a)
    db = dm[b] if b in dm else partial_distance(header, rows, b)
    better = "a" if da <= db else "b"
    gi, wi = (a, b) if better == "a" else (b, a)
    goals = goal_columns(header)
    feats = feature_columns(header, goals)
    cands = []
    for ci, numeric in feats:
        g, w = cell(rows[gi], ci), cell(rows[wi], ci)
        if is_missing(g) or is_missing(w) or g == w:
            continue
        if numeric:
            try:
                gv, wv = float(g), float(w)
            except ValueError:
                continue
            xs, ys = [], []
            for n, s in dm.items():
                try:
                    xs.append(float(cell(rows[n], ci)))
                    ys.append(s)
                except ValueError:
                    pass
            if not xs:
                continue
            r = pearson(xs, ys)
            span = max(xs) - min(xs)
            if span == 0 or gv == wv:
                continue
            move = (gv - wv) / span
            contrib = -r * move  # positive: better row moved toward lower distance
            if contrib > 0:
                cands.append((contrib, ci, r, True))
        else:
            sums = {}
            for n, s in dm.items():
                v = cell(rows[n], ci)
                sums.setdefault(v, []).append(s)
            if g in sums and w in sums:
                gm = sum(sums[g]) / len(sums[g])
                wm = sum(sums[w]) / len(sums[w])
                if wm - gm > 0:
                    cands.append((wm - gm, ci, 0.0, False))
    cands.sort(key=lambda t: -t[0])
    top = cands[:5]
    return better, da, db, top, gi, wi


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, da, db, top, gi, wi = explain(header, rows, a, b)
    goals = goal_columns(header)
    print(f"Plan {'A' if better == 'a' else 'B'} (row {gi}) is closer to the "
          f"ideal on {', '.join(g[1] for g in goals)} than the other "
          f"(row {wi}): distance {da if better == 'a' else db:.4f} vs "
          f"{db if better == 'a' else da:.4f} (0 = best).")
    print("Goal values:")
    for i, h, _ in goals:
        print(f"  {h}: row {a} = {cell(rows[a], i)}, row {b} = {cell(rows[b], i)}")
    print("Reasons (settings that differ, and which across all plans go with "
          "better results):")
    reasons = []
    for contrib, ci, r, numeric in top:
        h = header[ci]
        va, vb = cell(rows[a], ci), cell(rows[b], ci)
        if numeric:
            trend = "higher" if r < 0 else "lower"
            why = (f"across all plans, {trend} {h} goes with better overall "
                   f"results (correlation {r:+.2f})")
        else:
            why = f"plans with {cell(rows[gi], ci)} for {h} score better on average"
        gv = cell(rows[gi], ci)
        print(f"  {h}: row {a} = {va}, row {b} = {vb}; the backed plan has "
              f"{gv}; {why}.")
        reasons.append({"column": h, "a": va, "b": vb})
    if not reasons:
        print("  No single setting clearly explains the gap; it comes from the "
              "combination of settings.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
