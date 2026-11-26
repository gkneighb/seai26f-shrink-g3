import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def roles(header):
    xs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        elif h[0].isupper() or True:
            xs.append(i)
    return xs, goals


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def build_features(header, rows, xs):
    cols = []
    for i in xs:
        raw = [(r[i].strip() if i < len(r) else "?") for r in rows]
        isnum = header[i][0].isupper()
        vals = [num(v) if v != "?" else None for v in raw]
        if isnum and any(v is not None for v in vals):
            good = [v for v in vals if v is not None]
            lo, hi = min(good), max(good)
            if hi == lo:
                continue
            cols.append(("n", [None if v is None else (v - lo) / (hi - lo) for v in vals]))
        else:
            cols.append(("s", [None if v == "?" else v for v in raw]))
    return cols


def dist(cols, a, b):
    s = 0.0
    n = 0
    for kind, c in cols:
        x, y = c[a], c[b]
        if x is None or y is None:
            continue
        n += 1
        if kind == "n":
            s += (x - y) ** 2
        else:
            s += 0.0 if x == y else 1.0
    return math.sqrt(s / n) if n else 1.0


def goal_vals(header, rows, goals, r):
    out = []
    for g in goals:
        v = num(rows[r][g]) if g < len(rows[r]) else None
        out.append(v)
    return out


def scores(header, rows, goals, labelled):
    raw = {r: goal_vals(header, rows, goals, r) for r in labelled}
    sc = {r: 0.0 for r in labelled}
    for k, g in enumerate(goals):
        good = [raw[r][k] for r in labelled if raw[r][k] is not None]
        if not good:
            continue
        lo, hi = min(good), max(good)
        for r in labelled:
            v = raw[r][k]
            n = 0.5 if v is None or hi == lo else (v - lo) / (hi - lo)
            if header[g].endswith("+"):
                n = 1 - n
            sc[r] += n / len(goals)
    return sc


def predict(cols, sc, r):
    ds = sorted((dist(cols, r, l), l) for l in sc)[:3]
    w = [1.0 / (d + 1e-3) for d, _ in ds]
    return sum(wi * sc[l] for wi, (_, l) in zip(w, ds)) / sum(w), ds[0][0]


def main(argv):
    header, rows = load(argv[1])
    cand = list(range(len(rows)))
    if len(argv) > 2:
        sel = []
        for a in argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < len(rows):
                    sel.append(int(t))
        if sel:
            cand = sorted(set(sel))
    xs, goals = roles(header)
    cols = build_features(header, rows, xs)
    budget = min(12, len(cand))
    labelled = []
    # diverse start: farthest-first
    first = cand[0]
    labelled.append(first)
    init = min(4, budget)
    while len(labelled) < init:
        best = max((c for c in cand if c not in labelled),
                   key=lambda c: min(dist(cols, c, l) for l in labelled))
        labelled.append(best)
    while len(labelled) < budget:
        sc = scores(header, rows, goals, labelled)
        best, bv = None, None
        for c in cand:
            if c in sc:
                continue
            p, d = predict(cols, sc, c)
            v = p - 0.5 * d
            if bv is None or v < bv:
                best, bv = c, v
        labelled.append(best)
    sc = scores(header, rows, goals, labelled)
    allsc = dict(sc)
    for c in cand:
        if c not in allsc:
            allsc[c] = predict(cols, sc, c)[0]
    # labelled rows have known scores; unlabeled are predictions
    picks = sorted(allsc, key=lambda c: allsc[c])[:12]
    print("Send these %d plans for full cost review (best first): %s" % (len(picks), picks))
    print("Goals were inspected for only %d plans: %s" % (len(labelled), labelled))
    print("Best inspected plan: row %d" % min(sc, key=sc.get))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv)
