import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def role_info(header):
    goals, ignore, feats = [], set(), []
    for i, h in enumerate(header):
        if h.endswith("X"):
            ignore.add(i)
        elif h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return goals, feats


def build_features(rows, feats):
    specs = []
    for c in feats:
        vals = [r[c].strip() if c < len(r) else "?" for r in rows]
        known = [v for v in vals if v != "?" and v != ""]
        nums = [tofloat(v) for v in known]
        if known and all(n is not None for n in nums):
            mean = sum(nums) / len(nums)
            sd = math.sqrt(sum((n - mean) ** 2 for n in nums) / len(nums)) or 1.0
            specs.append(("num", c, mean, sd))
        else:
            cats = sorted(set(known))
            specs.append(("cat", c, cats))
    X = []
    for r in rows:
        x = []
        for s in specs:
            v = r[s[1]].strip() if s[1] < len(r) else "?"
            if s[0] == "num":
                n = tofloat(v)
                x.append(0.0 if n is None else (n - s[2]) / s[3])
            else:
                for cat in s[2]:
                    x.append(1.0 if v == cat else 0.0)
        X.append(x)
    return X


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(M[k][i]))
        M[i], M[p] = M[p], M[i]
        d = M[i][i]
        if abs(d) < 1e-12:
            continue
        for j in range(i, n + 1):
            M[i][j] /= d
        for k in range(n):
            if k != i and M[k][i] != 0:
                f = M[k][i]
                for j in range(i, n + 1):
                    M[k][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def ridge_fit(X, y, lam=1.0):
    d = len(X[0]) + 1
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, t in zip(X, y):
        xe = x + [1.0]
        for i in range(d):
            b[i] += xe[i] * t
            for j in range(d):
                A[i][j] += xe[i] * xe[j]
    for i in range(d - 1):
        A[i][i] += lam
    return solve(A, b)


def knn_predict(X, y, q, k=5):
    ds = sorted((math.dist(x, q), t) for x, t in zip(X, y))[:k]
    w = [1.0 / (d + 1e-6) for d, _ in ds]
    return sum(wi * t for wi, (_, t) in zip(w, ds)) / sum(w)


def predict(Xtr, ytr, q):
    if not ytr:
        return 0.0
    if len(ytr) < 3 or not Xtr[0]:
        return sum(ytr) / len(ytr)
    k = knn_predict(Xtr, ytr, q)
    try:
        w = ridge_fit(Xtr, ytr)
        lin = sum(a * b for a, b in zip(w, q + [1.0]))
    except Exception:
        lin = k
    lo, hi = min(ytr), max(ytr)
    lin = min(max(lin, lo), hi)
    return 0.5 * k + 0.5 * lin


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals, feats = role_info(header)
    X = build_features(rows, feats)
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    else:
        targets = [i for i, r in enumerate(rows)
                   if goals and all(g < len(r) and r[g].strip() == "?" for g in goals)]
    guesses = {}
    for i in targets:
        if i < 0 or i >= len(rows):
            continue
        out = {}
        for g in goals:
            Xtr, ytr = [], []
            for j, r in enumerate(rows):
                if j == i or g >= len(r):
                    continue
                v = tofloat(r[g].strip())
                if v is None:
                    continue
                Xtr.append(X[j])
                ytr.append(v)
            out[header[g]] = round(predict(Xtr, ytr, X[i]), 6)
        guesses[str(i)] = out
    for k, v in guesses.items():
        for g, val in v.items():
            print(f"Row {k}: estimated {g} = {val}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
