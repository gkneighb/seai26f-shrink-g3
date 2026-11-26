import sys
import csv
import math
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build_features(header, rows, goal_idx, ignore):
    cols = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]
    feats = [[] for _ in rows]
    for c in cols:
        raw = [r[c].strip() if c < len(r) else "?" for r in rows]
        vals = [v for v in raw if v != "?"]
        numeric = True
        for v in vals:
            try:
                float(v)
            except ValueError:
                numeric = False
                break
        if numeric and vals:
            nums = [float(v) for v in vals]
            lo, hi = min(nums), max(nums)
            mean = sum(nums) / len(nums)
            span = (hi - lo) or 1.0
            for k, v in enumerate(raw):
                x = mean if v == "?" else float(v)
                feats[k].append((x - lo) / span)
        else:
            cats = sorted(set(vals))
            for k, v in enumerate(raw):
                for cat in cats:
                    feats[k].append(1.0 if v == cat else 0.0)
    return feats


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def cholesky(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][i] = math.sqrt(max(s, 1e-12))
            else:
                L[i][j] = s / L[j][j]
    return L


def solve_chol(L, b):
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x, y


def propose(feats, cands, labelled, ys, kappa, ls):
    n = len(labelled)
    m = sum(ys) / n
    sd = math.sqrt(sum((y - m) ** 2 for y in ys) / n) or 1.0
    z = [(y - m) / sd for y in ys]
    kern = lambda a, b: math.exp(-d2(a, b) / (2 * ls * ls))
    K = [[kern(feats[labelled[i]], feats[labelled[j]]) + (1e-3 if i == j else 0.0)
          for j in range(n)] for i in range(n)]
    L = cholesky(K)
    alpha, _ = solve_chol(L, z)
    best, bs = None, float("inf")
    for c in cands:
        k = [kern(feats[c], feats[l]) for l in labelled]
        mu = sum(a * b for a, b in zip(alpha, k))
        _, v = solve_chol(L, k)
        var = max(1.0 - sum(t * t for t in v), 0.0)
        score = mu - kappa * math.sqrt(var)
        if score < bs:
            bs, best = score, c
    return best


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx, ignore = set(), set()
    for i, h in enumerate(header):
        if h.endswith("X"):
            ignore.add(i)
        elif h.endswith("+") or h.endswith("-"):
            goal_idx.add(i)
    goal = sorted(goal_idx)[0]
    feats = build_features(header, rows, goal_idx, ignore)
    n = len(rows)

    if len(sys.argv) > 2:
        cand_all = [int(x) for x in sys.argv[2:] if x.isdigit() and int(x) < n]
    else:
        cand_all = list(range(n))
    budget = 12
    dim = len(feats[0]) if feats else 1
    ls = 0.35 * math.sqrt(dim)

    labelled, ys = [], []
    tried = set()

    def look(i):
        tried.add(i)
        v = rows[i][goal].strip() if goal < len(rows[i]) else "?"
        try:
            y = float(v)
        except ValueError:
            return False
        labelled.append(i)
        ys.append(y)
        return True

    # initial spread: farthest-point sampling from the point nearest the centre
    centre = [sum(f[k] for f in feats) / n for k in range(dim)]
    first = min(cand_all, key=lambda i: d2(feats[i], centre))
    init = [first]
    n_init = min(5, budget)
    while len(init) < n_init and len(init) < len(cand_all):
        nxt = max((c for c in cand_all if c not in init),
                  key=lambda c: min(d2(feats[c], feats[j]) for j in init))
        init.append(nxt)
    used = 0
    for i in init:
        if used >= budget:
            break
        used += 1
        look(i)

    while used < budget:
        cands = [c for c in cand_all if c not in tried]
        if not cands:
            break
        if len(labelled) < 2:
            c = max(cands, key=lambda c: min(d2(feats[c], feats[j]) for j in tried))
        else:
            kappa = 1.5 * (budget - used) / budget
            c = propose(feats, cands, labelled, ys, kappa, ls)
        used += 1
        look(c)

    order = sorted(range(len(labelled)), key=lambda k: ys[k])
    picks = [labelled[k] for k in order]
    print("Looked at the bill for %d setups; recommended runs (cheapest first):" % len(labelled))
    for k in order:
        print("  row %d: %s = %g" % (labelled[k], header[goal], ys[k]))
    print("RESULT " + json.dumps({"labelled": list(tried), "picks": picks}))


if __name__ == "__main__":
    main()
