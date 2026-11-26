import json
import math
import sys

from ask1 import load, goal_indices, to_float, rank
from ask2 import feature_indices, build_stats, predict, is_num


def goal_vector(header, rows, r, gi, train, feats, stats):
    v = [to_float(rows[r][i]) if i < len(rows[r]) else None for i in gi]
    if all(x is not None for x in v):
        return v, False
    if not train:
        return [0.0] * len(gi), True
    g = predict(header, rows, r, train, feats, gi, stats)
    return [g[header[i]] for i in gi], True


def compare_rows(header, rows, a, b):
    gi = goal_indices(header)
    feats = feature_indices(header, gi)
    train = []
    for r in range(len(rows)):
        v = [to_float(rows[r][i]) if i < len(rows[r]) else None for i in gi]
        if all(x is not None for x in v):
            train.append(r)
    stats = build_stats(header, rows, feats, train)
    allv = [[to_float(rows[r][i]) for i in gi] for r in train]
    va, pa = goal_vector(header, rows, a, gi, train, feats, stats)
    vb, pb = goal_vector(header, rows, b, gi, train, feats, stats)
    pool = allv + [va, vb]
    lo = [min(v[k] for v in pool) for k in range(len(gi))]
    hi = [max(v[k] for v in pool) for k in range(len(gi))]

    def norm(v):
        return [((x - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0)
                for k, x in enumerate(v)]

    na, nb = norm(va), norm(vb)
    sa = math.sqrt(sum(x * x for x in na) / len(gi)) if gi else 0.0
    sb = math.sqrt(sum(x * x for x in nb) / len(gi)) if gi else 0.0
    better = "a" if sa <= sb else "b"
    return gi, feats, train, va, vb, na, nb, sa, sb, better, pa, pb


def cell(rows, r, i):
    return rows[r][i].strip() if i < len(rows[r]) else "?"


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        print('RESULT {"better": "a", "reasons": []}')
        return
    header, rows = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    (gi, feats, train, va, vb, na, nb, sa, sb, better,
     pa, pb) = compare_rows(header, rows, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    nw, nl = (na, nb) if better == "a" else (nb, na)

    print(f"Plan A = row {a}, plan B = row {b}.")
    print(f"Distance to ideal (0 = best on all goals): A={sa:.4f}, B={sb:.4f}")
    if pa or pb:
        print("Note: goals missing for some plan; estimated from nearest costed plans.")
    print(f"Plan {better.upper()} is better overall.")

    reasons = []
    goal_reasons = []
    for k, g in enumerate(gi):
        if nw[k] < nl[k]:
            goal_reasons.append((nl[k] - nw[k], g))
    goal_reasons.sort(reverse=True)
    for gap, g in goal_reasons:
        reasons.append((g, f"{header[g]} is lower (better) in plan {better.upper()}: "
                           f"{cell(rows, win, g)} vs {cell(rows, lose, g)}"))
    for k, g in enumerate(gi):
        if nw[k] > nl[k]:
            print(f"Trade-off: {header[g]} is worse in plan {better.upper()} "
                  f"({cell(rows, win, g)} vs {cell(rows, lose, g)}).")

    _, scored = rank(header, rows, train)
    sc = {r: s for s, r in scored}
    feat_reasons = []
    for i in feats:
        xa, xb = cell(rows, a, i), cell(rows, b, i)
        if xa == xb or xa in ("?", "") or xb in ("?", ""):
            continue
        xw, xl = cell(rows, win, i), cell(rows, lose, i)

        def group(x):
            out = []
            for r in sc:
                y = cell(rows, r, i)
                if is_num(header[i]):
                    fx, fy = to_float(x), to_float(y)
                    if fx is not None and fy is not None and fx == fy:
                        out.append(sc[r])
                elif y == x:
                    out.append(sc[r])
            return out

        gw, gl = group(xw), group(xl)
        if len(gw) < 2 or len(gl) < 2:
            continue
        mw, ml = sum(gw) / len(gw), sum(gl) / len(gl)
        if mw < ml:
            feat_reasons.append((ml - mw, i, xw, xl, mw, ml))
    feat_reasons.sort(reverse=True)
    for gap, i, xw, xl, mw, ml in feat_reasons[:4]:
        reasons.append((i, f"{header[i]} = {xw} in plan {better.upper()} vs {xl}: "
                           f"past plans with {xw} average a distance-to-ideal of "
                           f"{mw:.3f}, those with {xl} average {ml:.3f}"))

    print("Reasons:")
    out = []
    for i, text in reasons:
        print("- " + text)
        out.append({"column": header[i], "a": cell(rows, a, i), "b": cell(rows, b, i)})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
