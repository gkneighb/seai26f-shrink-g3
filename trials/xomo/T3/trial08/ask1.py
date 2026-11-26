import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except Exception:
        return None


def analyse(path, subset=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    # all goals here are minimised; honour + if present
    sign = {i: (1 if header[i].endswith("-") else -1) for i in goals}
    cand = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        vals = []
        ok = True
        for i in goals:
            v = to_num(r[i]) if i < len(r) else None
            if v is None or (isinstance(v, float) and math.isnan(v)):
                ok = False
                break
            vals.append(v * sign[i])
        if ok:
            cand.append((n, vals))
    if not cand:
        return header, rows, []
    k = len(goals)
    lo = [min(c[1][j] for c in cand) for j in range(k)]
    hi = [max(c[1][j] for c in cand) for j in range(k)]
    scored = []
    for n, vals in cand:
        norm = [(vals[j] - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0
                for j in range(k)]
        d = math.sqrt(sum(x * x for x in norm) / k)
        scored.append((d, n, vals))
    scored.sort()
    return header, rows, [(s, n, v) for s, n, v in scored], goals


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(x) for x in sys.argv[2:])
        except ValueError:
            subset = None
    res = analyse(path, subset)
    header, rows, scored, goals = res
    top = scored[:5]
    print("Plans closest to the ideal on effort, months, defects and risk together")
    print("(distance 0 = best on every goal in this data, 1 = worst on every goal):")
    for d, n, v in top:
        gs = ", ".join("%s=%s" % (header[i], rows[n][i]) for i in goals)
        print("row %d: score %.4f; %s" % (n, d, gs))
    print("RESULT " + json.dumps({"best": [n for _, n, _ in top]}))


if __name__ == "__main__":
    main()
