import csv
import sys
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def tonum(s):
    try:
        return float(s)
    except ValueError:
        return None


def goal_columns(header):
    return [i for i, h in enumerate(header)
            if h[-1] in "+-" and not h.endswith("X")]


def norms(header, data, goals):
    ranges = {}
    for i in goals:
        vals = [tonum(r[i]) for r in data if i < len(r)]
        vals = [v for v in vals if v is not None]
        ranges[i] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    return ranges


def loss(row, header, goals, ranges):
    total = 0.0
    n = 0
    for i in goals:
        v = tonum(row[i]) if i < len(row) else None
        if v is None:
            continue
        lo, hi = ranges[i]
        x = (v - lo) / (hi - lo) if hi > lo else 0.0
        # best value: 0 if maximising is 1, minimising is 0
        best = 1.0 if header[i].endswith("+") else 0.0
        total += (x - best) ** 2
        n += 1
    return math.sqrt(total / n) if n else float("inf")


def main():
    path = sys.argv[1]
    header, data = load(path)
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    ra, rb = data[a], data[b]
    goals = goal_columns(header)
    ranges = norms(header, data, goals)
    la = loss(ra, header, goals, ranges)
    lb = loss(rb, header, goals, ranges)
    better = "a" if la <= lb else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    reasons = []
    for i in goals:
        vw, vl = tonum(win[i]), tonum(lose[i])
        if vw is None or vl is None:
            continue
        good = vw > vl if header[i].endswith("+") else vw < vl
        if good:
            reasons.append(i)
    if not reasons:
        reasons = [i for i in goals if ra[i] != rb[i]] or goals

    name = {"a": "plan A (row %d)" % a, "b": "plan B (row %d)" % b}
    other = "b" if better == "a" else "a"
    print("Recommendation: %s is the better plan than %s." % (name[better], name[other]))
    print("Overall distance to the ideal (0 = best on all goals, scaled over the whole data set): "
          "A = %.3f, B = %.3f." % (la, lb))
    print("Reasons (all goals are to be minimised, lower is better):")
    for i in reasons:
        print("- %s: %s has %s versus %s for %s, which is lower."
              % (header[i], name[better], win[i], lose[i], name[other]))
    worse = [i for i in goals if i not in reasons
             and tonum(ra[i]) is not None and tonum(rb[i]) is not None
             and ra[i] != rb[i]]
    for i in worse:
        print("- Caveat on %s: %s is not better here (%s vs %s)."
              % (header[i], name[better], win[i], lose[i]))

    out = {"better": better,
           "reasons": [{"column": header[i], "a": ra[i], "b": rb[i]} for i in reasons]}
    import json
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
