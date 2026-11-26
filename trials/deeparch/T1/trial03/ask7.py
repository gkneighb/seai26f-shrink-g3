import csv
import json
import math
import sys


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


def build_features(header, rows, goal_idx, ignore):
    cols = [j for j, h in enumerate(header) if j not in goal_idx and j not in ignore]
    feats = [[] for _ in rows]
    for j in cols:
        vals = [r[j].strip() if j < len(r) else "?" for r in rows]
        nums = [num(v) if v != "?" else None for v in vals]
        known = [v for v in vals if v != "?"]
        if known and all(num(v) is not None for v in known):
            ks = [x for x in nums if x is not None]
            lo, hi = min(ks), max(ks)
            span = (hi - lo) or 1.0
            mean = (sum(ks) / len(ks) - lo) / span
            for i, x in enumerate(nums):
                feats[i].append(mean if x is None else (x - lo) / span)
        else:
            cats = sorted(set(known))
            for c in cats:
                for i, v in enumerate(vals):
                    feats[i].append(0.5 if v == "?" else (1.0 if v == c else 0.0))
    return feats


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    names = [h.strip() for h in header]
    goal_idx = []
    ignore = set()
    for j, h in enumerate(names):
        if h.endswith("X"):
            ignore.add(j)
        elif h.endswith("+") or h.endswith("-"):
            goal_idx.append(j)
    gj = goal_idx[0]
    sign = 1.0 if names[gj].endswith("-") else -1.0  # we minimise sign*value

    n = len(rows)
    cand = list(range(n))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for tok in a.replace(",", " ").split():
                if tok.isdigit() and int(tok) < n:
                    sel.append(int(tok))
        if sel:
            cand = sorted(set(sel))

    feats = build_features(header, rows, set(goal_idx), ignore)
    labelled = {}  # row -> cost (lower better)

    def label(i):
        v = rows[i][gj].strip() if gj < len(rows[i]) else "?"
        x = num(v) if v != "?" else None
        labelled[i] = None if x is None else sign * x

    budget = min(12, len(cand))
    n_init = min(5, budget)

    # initial: closest to centroid, then farthest-first
    dim = len(feats[0]) if feats else 0
    cen = [sum(feats[i][k] for i in cand) / len(cand) for k in range(dim)]
    first = min(cand, key=lambda i: dist(feats[i], cen))
    label(first)
    while len(labelled) < n_init:
        best, bd = None, -1
        for i in cand:
            if i in labelled:
                continue
            d = min(dist(feats[i], feats[j]) for j in labelled)
            if d > bd:
                best, bd = i, d
        label(best)

    scale = math.sqrt(dim) or 1.0
    while len(labelled) < budget:
        known = {i: v for i, v in labelled.items() if v is not None}
        if len(known) < 2:
            best, bd = None, -1
            for i in cand:
                if i in labelled:
                    continue
                d = min(dist(feats[i], feats[j]) for j in labelled)
                if d > bd:
                    best, bd = i, d
            label(best)
            continue
        vs = list(known.values())
        mu = sum(vs) / len(vs)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vs) / len(vs)) or 1.0
        remaining = budget - len(labelled)
        kappa = 0.8 if remaining > 3 else 0.2
        best, bs = None, None
        for i in cand:
            if i in labelled:
                continue
            ds = sorted((dist(feats[i], feats[j]), j) for j in known)[:3]
            ws = [1.0 / (d + 1e-6) ** 2 for d, _ in ds]
            pred = sum(w * (known[j] - mu) / sd for w, (_, j) in zip(ws, ds)) / sum(ws)
            nn = min(dist(feats[i], feats[j]) for j in labelled)
            score = pred - kappa * nn / scale * 4
            if bs is None or score < bs:
                best, bs = i, score
        label(best)

    got = [(v, i) for i, v in labelled.items() if v is not None]
    got.sort()
    picks = [i for _, i in got]
    print("Labelled %d rows (goal: %s)." % (len(labelled), names[gj]))
    for v, i in got:
        print("row %d: %s = %s" % (i, names[gj], rows[i][gj]))
    if picks:
        print("Cheapest setup found: row %d" % picks[0])
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main()
