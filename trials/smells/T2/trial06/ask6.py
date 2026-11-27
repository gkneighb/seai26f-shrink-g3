import sys
import json

from ask1 import load, score_rows
from ask2 import num


def corr_weights(header, rows, feats, goal_vals):
    n = len(rows)
    mg = sum(goal_vals) / n if n else 0.0
    vg = sum((g - mg) ** 2 for g in goal_vals)
    cols = {}
    weights = {}
    for i in feats:
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        nums = [v for v in vals if v is not None]
        lo = min(nums) if nums else 0.0
        hi = max(nums) if nums else 1.0
        if hi <= lo:
            hi = lo + 1
        xs = [((v - lo) / (hi - lo)) if v is not None else 0.0 for v in vals]
        cols[i] = (lo, hi)
        mx = sum(xs) / n if n else 0.0
        vx = sum((x - mx) ** 2 for x in xs)
        cov = sum((x - mx) * (g - mg) for x, g in zip(xs, goal_vals))
        weights[i] = cov / (vx * vg) ** 0.5 if vx > 0 and vg > 0 else 0.0
    return cols, weights


def explain(header, rows, a, b):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    scores, goal_vals = score_rows(header, rows)
    ka = (goal_vals[a], scores[a])
    kb = (goal_vals[b], scores[b])
    better = "a" if ka >= kb else "b"
    cols, weights = corr_weights(header, rows, feats, goal_vals)
    cands = []
    for i in feats:
        va = rows[a][i] if i < len(rows[a]) else "?"
        vb = rows[b][i] if i < len(rows[b]) else "?"
        na, nb = num(va), num(vb)
        if na is None or nb is None or na == nb:
            continue
        lo, hi = cols[i]
        contrib = weights[i] * (na - nb) / (hi - lo)
        if better == "b":
            contrib = -contrib
        cands.append((abs(contrib), contrib, i, va, vb))
    cands.sort(key=lambda c: -c[0])
    return better, cands[:5], goal_vals, scores


def main():
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, top, gv, sc = explain(header, rows, a, b)
    name = {"a": a, "b": b}[better]
    print(f"Row {a}: smell flags={gv[a]:.0f}, score={sc[a]:.3f}")
    print(f"Row {b}: smell flags={gv[b]:.0f}, score={sc[b]:.3f}")
    print(f"Row {name} is the more smelly (better flagged) method. Main reasons:")
    reasons = []
    for _, contrib, i, va, vb in top:
        direction = "pushes toward" if contrib > 0 else "pushes against"
        print(f"- {header[i]}: row {a}={va}, row {b}={vb} ({direction} the flag)")
        reasons.append({"column": header[i], "a": va, "b": vb})
    print("To act: reduce the metrics above in the flagged method "
          "(split it up, move envied-data logic to its own class).")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
