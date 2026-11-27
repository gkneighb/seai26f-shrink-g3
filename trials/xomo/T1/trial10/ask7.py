import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def roles(header):
    xs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, 1 if h.endswith("+") else -1))
        else:
            xs.append((i, h[0].isupper()))
    return xs, goals


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def build_features(data, xs):
    cols = []
    for i, isnum in xs:
        vals = [r[i].strip() if i < len(r) else "?" for r in data]
        if isnum:
            nums = [num(v) if v != "?" else None for v in vals]
            known = [v for v in nums if v is not None]
            lo = min(known) if known else 0
            hi = max(known) if known else 1
            span = (hi - lo) or 1
            cols.append((True, [None if v is None else (v - lo) / span for v in nums]))
        else:
            cols.append((False, [None if v == "?" else v for v in vals]))
    return cols


def dist(cols, a, b):
    s = 0.0
    for isnum, c in cols:
        x, y = c[a], c[b]
        if x is None or y is None:
            d = 0.5 if isnum else 1.0
        elif isnum:
            d = abs(x - y)
        else:
            d = 0.0 if x == y else 1.0
        s += d * d
    return s ** 0.5


def main():
    path = sys.argv[1]
    header, data = load(path)
    xs, goals = roles(header)
    n = len(data)
    cand = list(range(n))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:] if 0 <= int(a) < n]
            if sel:
                cand = sel
        except ValueError:
            pass
    cols = build_features(data, xs)
    budget = min(12, len(cand))
    labelled = []
    goalvals = {}

    def label(r):
        if r in goalvals:
            return
        vals = []
        for i, sign in goals:
            v = num(data[r][i]) if i < len(data[r]) else None
            vals.append(v)
        goalvals[r] = vals
        labelled.append(r)

    def scores():
        ng = len(goals)
        los, his = [], []
        for g in range(ng):
            known = [goalvals[r][g] for r in labelled if goalvals[r][g] is not None]
            los.append(min(known) if known else 0)
            his.append(max(known) if known else 1)
        out = {}
        for r in labelled:
            t = 0.0
            for g in range(ng):
                v = goalvals[r][g]
                span = (his[g] - los[g]) or 1
                nv = 0.5 if v is None else (v - los[g]) / span
                if goals[g][1] > 0:
                    nv = 1 - nv
                t += nv * nv
            out[r] = (t / max(ng, 1)) ** 0.5
        return out

    if not cand:
        print("No rows.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # Initial: farthest-point sampling for diversity
    n_init = min(6, budget)
    # start with the most central row
    first = min(cand, key=lambda a: sum(dist(cols, a, b) for b in cand[:: max(1, len(cand) // 60)]))
    label(first)
    while len(labelled) < n_init:
        best = max((c for c in cand if c not in goalvals),
                   key=lambda c: min(dist(cols, c, l) for l in labelled))
        label(best)

    # Exploit: kNN surrogate on scores
    while len(labelled) < budget:
        sc = scores()
        bestc, bestp = None, None
        for c in cand:
            if c in goalvals:
                continue
            ds = sorted((dist(cols, c, l), l) for l in labelled)[:3]
            w = [1.0 / (d + 1e-6) for d, _ in ds]
            p = sum(wi * sc[l] for wi, (_, l) in zip(w, ds)) / sum(w)
            if bestp is None or p < bestp:
                bestc, bestp = c, p
        if bestc is None:
            break
        label(bestc)

    sc = scores()
    picks = sorted(labelled, key=lambda r: sc[r])
    print("Recommended plans to send for full cost review (best first):")
    gn = [header[i] for i, _ in goals]
    for r in picks:
        vals = ", ".join(f"{k}={v}" for k, v in zip(gn, goalvals[r]))
        print(f"  row {r}: score {sc[r]:.3f} ({vals})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
