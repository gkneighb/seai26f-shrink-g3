import csv
import json
import sys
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


def roles(header):
    xs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, 1.0 if h.endswith("+") else -1.0))
        elif h[0].isupper():
            xs.append(i)
    return xs, goals


def build_features(data, xs):
    cols = []
    for i in xs:
        vals = [num(r[i]) if i < len(r) else None for r in data]
        known = [v for v in vals if v is not None]
        if not known:
            continue
        lo, hi = min(known), max(known)
        mid = (lo + hi) / 2
        span = (hi - lo) or 1.0
        cols.append([((v if v is not None else mid) - lo) / span for v in vals])
    return [list(t) for t in zip(*cols)] if cols else [[0.0] for _ in data]


def dist(a, b):
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b))) / math.sqrt(max(len(a), 1))


def goal_vector(row, goals):
    out = []
    for i, sign in goals:
        v = num(row[i]) if i < len(row) else None
        out.append(None if v is None else -sign * v)  # lower is better
    return out


def scores(labelled, gv):
    ids = list(labelled)
    if not ids:
        return {}
    k = len(gv[ids[0]])
    rng = []
    for j in range(k):
        vs = [gv[r][j] for r in ids if gv[r][j] is not None]
        if vs:
            rng.append((min(vs), (max(vs) - min(vs)) or 1.0))
        else:
            rng.append((0.0, 1.0))
    res = {}
    for r in ids:
        parts = [(gv[r][j] - rng[j][0]) / rng[j][1] for j in range(k) if gv[r][j] is not None]
        res[r] = sum(parts) / len(parts) if parts else 1.0
    return res


def choose(feats, gv, candidates, budget=12):
    cand = list(candidates)
    budget = min(budget, len(cand))
    n = len(feats[0])
    center = [sum(feats[r][j] for r in cand) / len(cand) for j in range(n)]
    first = min(cand, key=lambda r: dist(feats[r], center))
    labelled = [first]
    init = min(4, budget)
    while len(labelled) < init:
        rest = [r for r in cand if r not in labelled]
        nxt = max(rest, key=lambda r: min(dist(feats[r], feats[l]) for l in labelled))
        labelled.append(nxt)
    while len(labelled) < budget:
        sc = scores(labelled, gv)
        best = None
        for r in cand:
            if r in labelled:
                continue
            ds = [(dist(feats[r], feats[l]), l) for l in labelled]
            ds.sort()
            near = ds[:3]
            w = [1.0 / (d + 1e-6) for d, _ in near]
            pred = sum(wi * sc[l] for wi, (_, l) in zip(w, near)) / sum(w)
            acq = pred - 0.3 * ds[0][0]
            if best is None or acq < best[0]:
                best = (acq, r)
        labelled.append(best[1])
    sc = scores(labelled, gv)
    picks = sorted(labelled, key=lambda r: sc[r])
    return labelled, picks, sc


def main():
    header, data = load(sys.argv[1])
    xs, goals = roles(header)
    feats = build_features(data, xs)
    gv = [goal_vector(r, goals) for r in data]
    candidates = list(range(len(data)))
    if len(sys.argv) > 2:
        sub = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < len(data):
                    sub.append(int(t))
        if sub:
            candidates = sorted(set(sub))
    if not candidates:
        print('RESULT {"labelled": [], "picks": []}')
        return
    labelled, picks, sc = choose(feats, gv, candidates)
    print("Recommended plans to send for full cost review (best first):")
    for r in picks:
        print(f"  row {r}: combined normalised goal score {sc[r]:.3f} (lower is better)")
    print(f"Best of these on EFFORT/MONTHS/DEFECTS/RISKS combined: row {picks[0]}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
