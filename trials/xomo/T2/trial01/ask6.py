import sys
import json
import math

from ask1 import load, goal_indexes, to_num, score_rows
from ask2 import feature_indexes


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


def cell(data, n, i):
    return data[n][i].strip() if i < len(data[n]) else "?"


def analyse(header, data, a, b):
    goals = goal_indexes(header)
    scored = score_rows(header, data, list(range(len(data))))
    dist = {n: d for d, n in scored}
    if a in dist and b in dist:
        better = "a" if dist[a] <= dist[b] else "b"
    elif a in dist:
        better = "a"
    elif b in dist:
        better = "b"
    else:
        better = "a"
    w, l = (a, b) if better == "a" else (b, a)

    reasons = []
    used = set()

    def add(i):
        used.add(i)
        reasons.append({"column": header[i], "a": cell(data, a, i), "b": cell(data, b, i)})

    # goals where the winner is better
    for g in goals:
        xw, xl = to_num(cell(data, w, g)), to_num(cell(data, l, g))
        if xw is None or xl is None or xw == xl:
            continue
        good = xw > xl if header[g].endswith("+") else xw < xl
        if good:
            add(g)

    # input settings that differ, favourable according to the data
    feats = feature_indexes(header, set(goals))
    cands = []
    for i in feats:
        h = header[i]
        vw, vl = cell(data, w, i), cell(data, l, i)
        if vw == vl or vw in ("?", "") or vl in ("?", ""):
            continue
        if h[:1].isupper():
            xw, xl = to_num(vw), to_num(vl)
            if xw is None or xl is None:
                continue
            xs, ys = [], []
            for n, d in dist.items():
                x = to_num(cell(data, n, i))
                if x is not None:
                    xs.append(x)
                    ys.append(d)
            if not xs:
                continue
            c = pearson(xs, ys)
            rng = max(xs) - min(xs)
            if rng == 0:
                continue
            if (xw - xl) * c < 0:
                cands.append((abs(c) * abs(xw - xl) / rng, i))
        else:
            groups = {}
            for n, d in dist.items():
                groups.setdefault(cell(data, n, i), []).append(d)
            if vw in groups and vl in groups:
                mw = sum(groups[vw]) / len(groups[vw])
                ml = sum(groups[vl]) / len(groups[vl])
                if mw < ml:
                    cands.append((ml - mw, i))
    cands.sort(reverse=True)
    for _, i in cands[:3]:
        if i not in used:
            add(i)
    return better, reasons, dist


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    header, data = load(sys.argv[1])
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons, dist = analyse(header, data, a, b)
    name = {"a": a, "b": b}[better]
    print(f"Plan {better.upper()} (row {name}) is the better plan.")
    if a in dist and b in dist:
        print(f"Normalised distance from the ideal (lower is better): "
              f"row {a}={dist[a]:.4f}, row {b}={dist[b]:.4f}.")
    print("Reasons:")
    for r in reasons:
        print(f"  {r['column']}: plan A = {r['a']}, plan B = {r['b']}")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
