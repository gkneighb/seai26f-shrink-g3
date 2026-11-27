import csv
import json
import sys
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def goal_indices(header):
    return [i for i, h in enumerate(header) if h and h[-1] in "+-" and h[0].isupper()]


def to_num(s):
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data, candidates):
    gi = goal_indices(header)
    vals = {}
    for r in candidates:
        row = data[r]
        v = [to_num(row[i]) if i < len(row) else None for i in gi]
        if all(x is not None for x in v):
            vals[r] = v
    if not vals:
        return gi, {}, {}
    # normalise over all rows with complete goals
    allv = {}
    for r, row in enumerate(data):
        v = [to_num(row[i]) if i < len(row) else None for i in gi]
        if all(x is not None for x in v):
            allv[r] = v
    lo = [min(v[k] for v in allv.values()) for k in range(len(gi))]
    hi = [max(v[k] for v in allv.values()) for k in range(len(gi))]
    scores = {}
    for r, v in vals.items():
        d = 0.0
        for k, g in enumerate(gi):
            span = hi[k] - lo[k]
            n = (v[k] - lo[k]) / span if span else 0.0
            if header[g].endswith("+"):
                n = 1 - n
            d += n * n
        scores[r] = math.sqrt(d / len(gi))
    return gi, vals, scores


def dominated_flags(header, gi, vals):
    sign = [1 if header[g].endswith("-") else -1 for g in gi]
    flags = {}
    for r, v in vals.items():
        dom = False
        for r2, w in vals.items():
            if r2 == r:
                continue
            a = [s * x for s, x in zip(sign, w)]
            b = [s * x for s, x in zip(sign, v)]
            if all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b)):
                dom = True
                break
        flags[r] = dom
    return flags


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    candidates = list(range(len(data)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    k = int(p)
                except ValueError:
                    continue
                if 0 <= k < len(data):
                    sel.append(k)
        if sel:
            candidates = sel
    gi, vals, scores = score_rows(header, data, candidates)
    flags = dominated_flags(header, gi, vals)
    order = sorted(scores, key=lambda r: (scores[r], r))
    top = order[:5]
    print("Best plans: closest to ideal (all goals minimised, normalised 0..1)")
    print("row score nondominated " + " ".join(header[g] for g in gi))
    for r in top:
        print(r, round(scores[r], 4), "yes" if not flags[r] else "no",
              " ".join(str(x) for x in vals[r]))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
