import csv
import sys
import json
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build(header, rows):
    goal_idx = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal_idx = i
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]
    cols = []
    for i in feat_idx:
        raw = [r[i].strip() if i < len(r) else "?" for r in rows]
        vals = []
        numeric = True
        for v in raw:
            if v == "?":
                vals.append(None)
                continue
            try:
                vals.append(float(v))
            except ValueError:
                numeric = False
                break
        if not numeric:
            cats = {}
            vals = []
            for v in raw:
                if v == "?":
                    vals.append(None)
                else:
                    vals.append(float(cats.setdefault(v, len(cats))))
        known = [v for v in vals if v is not None]
        if not known:
            cols.append([0.5] * len(rows))
            continue
        lo, hi = min(known), max(known)
        rng = (hi - lo) or 1.0
        cols.append([0.5 if v is None else (v - lo) / rng for v in vals])
    X = [[c[k] for c in cols] for k in range(len(rows))]
    return X, goal_idx


def goal_of(rows, i, gi):
    try:
        return float(rows[i][gi])
    except (ValueError, IndexError):
        return None


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def invert(M):
    n = len(M)
    A = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        pv = A[c][c] or 1e-12
        A[c] = [v / pv for v in A[c]]
        for r in range(n):
            if r != c:
                f = A[r][c]
                if f:
                    A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return [row[n:] for row in A]


def gp_fit(X, lab, ys, ls):
    n = len(lab)
    mu = sum(ys) / n
    sd = math.sqrt(sum((y - mu) ** 2 for y in ys) / n) or 1.0
    z = [(y - mu) / sd for y in ys]
    K = [[math.exp(-d2(X[a], X[b]) / (2 * ls * ls)) + (0.01 if a == b else 0.0)
          for b in lab] for a in lab]
    Ki = invert(K)
    alpha = [sum(Ki[i][j] * z[j] for j in range(n)) for i in range(n)]
    return mu, sd, Ki, alpha


def gp_pred(x, X, lab, model, ls):
    mu, sd, Ki, alpha = model
    k = [math.exp(-d2(x, X[b]) / (2 * ls * ls)) for b in lab]
    m = sum(a * b for a, b in zip(k, alpha))
    n = len(lab)
    q = sum(k[i] * Ki[i][j] * k[j] for i in range(n) for j in range(n))
    var = max(1.0 - q, 0.0)
    return mu + sd * m, math.sqrt(var) * sd


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, gi = build(header, rows)
    cand = [i for i in range(len(rows)) if goal_of(rows, i, gi) is not None]
    if len(sys.argv) > 2:
        try:
            sel = {int(a) for a in sys.argv[2:]}
            c2 = [i for i in cand if i in sel]
            if c2:
                cand = c2
        except ValueError:
            pass
    budget = min(12, len(cand))
    if budget == 0:
        print("No usable rows.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    dim = len(X[0]) if X else 1
    ls = 0.5 * math.sqrt(dim) * 0.6

    # initial design: farthest-point from the centroid-nearest row
    cen = [sum(X[i][k] for i in cand) / len(cand) for k in range(dim)]
    first = min(cand, key=lambda i: d2(X[i], cen))
    lab = [first]
    n_init = min(5, budget)
    mind = {i: d2(X[i], X[first]) for i in cand}
    while len(lab) < n_init:
        nxt = max((i for i in cand if i not in lab), key=lambda i: mind[i])
        lab.append(nxt)
        for i in cand:
            mind[i] = min(mind[i], d2(X[i], X[nxt]))
    ys = [goal_of(rows, i, gi) for i in lab]

    while len(lab) < budget:
        model = gp_fit(X, lab, ys, ls)
        labset = set(lab)
        best, bs = None, None
        for i in cand:
            if i in labset:
                continue
            m, s = gp_pred(X[i], X, lab, model, ls)
            score = m - 1.0 * s
            if bs is None or score < bs:
                best, bs = i, score
        lab.append(best)
        ys.append(goal_of(rows, best, gi))

    order = sorted(range(len(lab)), key=lambda j: ys[j])
    picks = [lab[j] for j in order]
    print("Recommended runs (best first, with observed bill):")
    for j in order:
        print(f"  row {lab[j]}: {ys[j]}")
    print(f"Cheapest found: row {picks[0]} at {ys[order[0]]}")
    print("RESULT " + json.dumps({"labelled": lab, "picks": picks}))


if __name__ == "__main__":
    main()
