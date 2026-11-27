import csv
import json
import sys
import math


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:]]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(path, a, b):
    header, data = load(path)
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    goals = [i for i, h in enumerate(header)
             if h[-1] in "+-" and i not in ignore]
    inputs = [i for i, h in enumerate(header)
              if i not in ignore and i not in goals and h[0].isupper()
              and h != "DATA"]

    def col(i):
        return [num(r[i]) if i < len(r) else None for r in data]

    stats = {}
    for i in goals + inputs:
        vals = [v for v in col(i) if v is not None]
        if vals:
            stats[i] = (min(vals), max(vals))

    def norm(i, v):
        if v is None or i not in stats:
            return None
        lo, hi = stats[i]
        return 0.0 if hi == lo else (v - lo) / (hi - lo)

    def loss(r):
        t = []
        for i in goals:
            n = norm(i, num(r[i]))
            if n is None:
                continue
            t.append(n if header[i].endswith("-") else 1 - n)
        return math.sqrt(sum(x * x for x in t) / len(t)) if t else 0.0

    losses = [loss(r) for r in data]
    ra, rb = data[a], data[b]
    better = "a" if losses[a] <= losses[b] else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    reasons = []
    lines = []
    for i in goals:
        va, vb = num(ra[i]), num(rb[i])
        if va is None or vb is None or va == vb:
            continue
        minim = header[i].endswith("-")
        wv, lv = num(win[i]), num(lose[i])
        if (wv < lv) == minim:
            reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
            lines.append(f"{header[i]}: plan {better} has {win[i]} vs {lose[i]} "
                         f"({'lower' if minim else 'higher'} is better)")

    # supporting input columns: those differing and tied to the overall loss
    cands = []
    for i in inputs:
        c = col(i)
        pairs = [(x, l) for x, l in zip(c, losses) if x is not None]
        na, nb = norm(i, num(ra[i])), norm(i, num(rb[i]))
        if len(pairs) < 3 or na is None or nb is None or na == nb:
            continue
        mx = sum(p[0] for p in pairs) / len(pairs)
        ml = sum(p[1] for p in pairs) / len(pairs)
        sxx = sum((p[0] - mx) ** 2 for p in pairs)
        syy = sum((p[1] - ml) ** 2 for p in pairs)
        if sxx == 0 or syy == 0:
            continue
        r = sum((p[0] - mx) * (p[1] - ml) for p in pairs) / math.sqrt(sxx * syy)
        cands.append((abs(r) * abs(na - nb), i, r))
    cands.sort(reverse=True)
    for score, i, r in cands[:3]:
        if score <= 0:
            continue
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
        lines.append(f"{header[i]}: plan a {ra[i]} vs plan b {rb[i]} "
                     f"(across projects, higher values go with "
                     f"{'worse' if r > 0 else 'better'} overall outcomes)")

    print(f"Plan {better} is preferred (overall distance to ideal: "
          f"a={losses[a]:.3f}, b={losses[b]:.3f}; lower is better).")
    print("Reasons:")
    for l in lines:
        print(" - " + l)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
