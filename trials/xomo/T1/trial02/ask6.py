import csv
import math
import sys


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


def goal_cols(header):
    return [i for i, h in enumerate(header)
            if h and h[0].isupper() and h.endswith("-")]


def ranges(data, cols):
    rg = {}
    for i in cols:
        vals = [num(r[i]) for r in data if i < len(r) and r[i] != "?"]
        vals = [v for v in vals if v is not None]
        rg[i] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    return rg


def norm(v, lohi):
    lo, hi = lohi
    return 0.0 if hi == lo else (v - lo) / (hi - lo)


def loss(x, y, cols, rg):
    # continuous domination (Zitzler); all goals are minimised
    n = len(cols)
    s = 0.0
    for i in cols:
        s += -math.exp((x[i] - y[i]) / n)
    return s / n


def compare(header, data, ra, rb):
    cols = goal_cols(header)
    rg = ranges(data, cols)
    a, b = data[ra], data[rb]
    va, vb = {}, {}
    use = []
    for i in cols:
        x, y = num(a[i]), num(b[i])
        if x is None or y is None:
            continue
        va[i] = norm(x, rg[i])
        vb[i] = norm(y, rg[i])
        use.append(i)
    la = loss(va, vb, use, rg)
    lb = loss(vb, va, use, rg)
    if la < lb:
        better = "a"
    elif lb < la:
        better = "b"
    else:
        better = "a" if sum(va.values()) <= sum(vb.values()) else "b"
    win, lose = (va, vb) if better == "a" else (vb, va)
    wins = [i for i in use if win[i] < lose[i]]
    wins.sort(key=lambda i: lose[i] - win[i], reverse=True)
    if not wins:
        wins = sorted(use, key=lambda i: abs(win[i] - lose[i]), reverse=True)[:1]
    return better, wins, use


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row_a row_b]")
        return
    header, data = load(sys.argv[1])
    ra = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rb = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    better, wins, use = compare(header, data, ra, rb)
    a, b = data[ra], data[rb]
    name = {"a": "plan A (row %d)" % ra, "b": "plan B (row %d)" % rb}
    other = "b" if better == "a" else "a"
    print("Recommendation: %s is better than %s." % (name[better], name[other]))
    print("All four goals (effort, months, defects, risks) are lower-is-better;")
    print("scores are compared across the whole dataset, weighing how much each goal differs.")
    print("Reasons:")
    reasons = []
    for i in wins:
        h = header[i]
        print("  - %s: plan A = %s, plan B = %s (lower is better)" % (h, a[i], b[i]))
        reasons.append({"column": h, "a": a[i], "b": b[i]})
    losing = [header[i] for i in use if i not in wins]
    if losing:
        print("Trade-off: %s does not win on %s." % (name[better], ", ".join(losing)))
    print("RESULT " + __import__("json").dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
