import csv
import sys
import json
import random


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def setup(header, rows):
    xs, gs = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            gs.append((i, 1 if h.endswith("+") else -1))
        elif h[0].isupper():
            vals = [num(r[i]) for r in rows if i < len(r)]
            if sum(v is not None for v in vals) > 0.5 * len(rows):
                xs.append(i)
    return xs, gs


def build_features(rows, xs):
    cols = []
    for i in xs:
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        known = [v for v in vals if v is not None]
        lo, hi = min(known), max(known)
        mid = (lo + hi) / 2
        span = (hi - lo) or 1.0
        cols.append([((v if v is not None else mid) - lo) / span for v in vals])
    return [[c[k] for c in cols] for k in range(len(rows))]


def dist(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5


def goal_vals(row, gs):
    out = []
    for i, s in gs:
        v = num(row[i]) if i < len(row) else None
        out.append(v)
    return out


def scores(labelled, gv, gs):
    n = len(gs)
    los, his = [], []
    for j in range(n):
        vs = [gv[r][j] for r in labelled if gv[r][j] is not None]
        los.append(min(vs) if vs else 0)
        his.append(max(vs) if vs else 1)
    res = {}
    for r in labelled:
        t = []
        for j, (_, sign) in enumerate(gs):
            v = gv[r][j]
            if v is None:
                t.append(1.0)
                continue
            span = (his[j] - los[j]) or 1.0
            z = (v - los[j]) / span
            if sign > 0:
                z = 1 - z
            t.append(z)
        res[r] = sum(t) / len(t) if t else 0.0
    return res


def choose(header, rows, budget=12):
    xs, gs = setup(header, rows)
    feats = build_features(rows, xs)
    gv = [goal_vals(r, gs) for r in rows]
    n = len(rows)
    budget = min(budget, n)
    rnd = random.Random(1)
    labelled = [rnd.randrange(n)]
    explore = min(6, budget)
    while len(labelled) < explore:
        best, bd = None, -1
        for k in range(n):
            if k in labelled:
                continue
            d = min(dist(feats[k], feats[l]) for l in labelled)
            if d > bd:
                best, bd = k, d
        labelled.append(best)
    while len(labelled) < budget:
        sc = scores(labelled, gv, gs)
        best, bp = None, None
        for k in range(n):
            if k in sc:
                continue
            ds = sorted((dist(feats[k], feats[l]), l) for l in labelled)[:3]
            w = [1 / (d + 1e-6) for d, _ in ds]
            p = sum(wi * sc[l] for wi, (_, l) in zip(w, ds)) / sum(w)
            if bp is None or p < bp:
                best, bp = k, p
        labelled.append(best)
    sc = scores(labelled, gv, gs)
    picks = sorted(labelled, key=lambda r: sc[r])
    return labelled, picks, sc, gv, gs, header


def main():
    header, rows = load(sys.argv[1])
    labelled, picks, sc, gv, gs, header = choose(header, rows)
    names = [header[i] for i, _ in gs]
    print("Recommended 12 plans for cost review (best first), by row number (from 0):")
    for r in picks:
        vals = ", ".join(f"{nm}={v}" for nm, v in zip(names, gv[r]))
        print(f"  row {r}: score={sc[r]:.3f} ({vals})")
    print("Score = mean normalised distance to the ideal across all goals (lower is better).")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
