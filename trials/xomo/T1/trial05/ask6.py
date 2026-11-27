import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:]]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def goal_cols(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and h[:1].isupper()]


def ranges(data, cols):
    rg = {}
    for i in cols:
        vals = [num(r[i]) for r in data if i < len(r) and num(r[i]) is not None]
        rg[i] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    return rg


def norm(v, lo, hi):
    return 0.0 if hi == lo else (v - lo) / (hi - lo)


def compare(header, data, a, b):
    cols = goal_cols(header)
    rg = ranges(data, cols)
    ra, rb = data[a], data[b]
    na, nb, used = {}, {}, []
    for i in cols:
        va, vb = num(ra[i]), num(rb[i])
        if va is None or vb is None:
            continue
        lo, hi = rg[i]
        na[i] = norm(va, lo, hi)
        nb[i] = norm(vb, lo, hi)
        used.append(i)
    n = max(len(used), 1)
    # continuous domination: lower loss is better (all goals minimised)
    loss_ab = sum(math.exp((na[i] - nb[i]) / n) for i in used) / n
    loss_ba = sum(math.exp((nb[i] - na[i]) / n) for i in used) / n
    better = "a" if loss_ab < loss_ba else "b"
    return better, used, na, nb


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, data = load(path)
    better, used, na, nb = compare(header, data, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    nw, nl = (na, nb) if better == "a" else (nb, na)
    wins = [i for i in used if nw[i] < nl[i]]
    wins.sort(key=lambda i: nl[i] - nw[i], reverse=True)
    if not wins:
        wins = [i for i in used if nw[i] != nl[i]]
    name = {"a": "plan A", "b": "plan B"}
    other = "b" if better == "a" else "a"
    print(f"Recommendation: {name[better]} (row {win}) is preferred over {name[other]} (row {lose}).")
    print("All four goals (effort, months, defects, risks) are to be minimised; lower is better.")
    print("Reasons:")
    reasons = []
    for i in wins:
        h = header[i]
        vw, vl = data[win][i], data[lose][i]
        print(f"- {h}: {name[better]} has {vw} versus {vl} for {name[other]}, "
              f"which is lower and therefore better.")
    worse = [i for i in used if nw[i] > nl[i]]
    for i in worse:
        print(f"- Trade-off: on {header[i]} {name[better]} is higher "
              f"({data[win][i]} vs {data[lose][i]}).")
    for i in wins:
        reasons.append({"column": header[i], "a": data[a][i], "b": data[b][i]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
