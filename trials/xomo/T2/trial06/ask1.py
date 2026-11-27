import csv
import sys
import json
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def goal_columns(header):
    cols = []
    for i, name in enumerate(header):
        name = name.strip()
        if name.endswith("X"):
            continue
        if name.endswith("-") or name.endswith("+"):
            if name[0].isupper():
                cols.append((i, name, -1 if name.endswith("-") else 1))
    return cols


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def rank(header, rows, subset=None):
    goals = goal_columns(header)
    cand = []
    for idx, r in enumerate(rows):
        if subset is not None and idx not in subset:
            continue
        vals = []
        ok = True
        for i, _, _ in goals:
            v = to_num(r[i]) if i < len(r) else None
            if v is None:
                ok = False
                break
            vals.append(v)
        if ok:
            cand.append((idx, vals))
    # normalise using all valid rows
    allvals = []
    for idx, r in enumerate(rows):
        vs = []
        for i, _, _ in goals:
            v = to_num(r[i]) if i < len(r) else None
            vs.append(v)
        if None not in vs:
            allvals.append(vs)
    lo = [min(v[k] for v in allvals) for k in range(len(goals))]
    hi = [max(v[k] for v in allvals) for k in range(len(goals))]
    scored = []
    for idx, vals in cand:
        d = 0.0
        for k, (_, _, sign) in enumerate(goals):
            span = hi[k] - lo[k]
            n = (vals[k] - lo[k]) / span if span else 0.0
            if sign > 0:
                n = 1 - n
            d += n * n
        scored.append((math.sqrt(d / len(goals)), idx, vals))
    scored.sort(key=lambda t: (t[0], t[1]))
    return goals, scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    goals, scored = rank(header, rows, subset)
    top = scored[:5]
    print("Plans closest to the ideal (lowest effort, months, defects, risk together),")
    print("ranked by normalised distance to the best possible point (0 = ideal):")
    names = [g[1] for g in goals]
    print("row\tscore\t" + "\t".join(names))
    for d, idx, vals in top:
        print("%d\t%.4f\t%s" % (idx, d, "\t".join("%g" % v for v in vals)))
    print("RESULT " + json.dumps({"best": [idx for _, idx, _ in top]}))


if __name__ == "__main__":
    main()
