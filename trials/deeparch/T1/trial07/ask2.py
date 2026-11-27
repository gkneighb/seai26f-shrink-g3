import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        d = M[i][i]
        if abs(d) < 1e-12:
            continue
        for j in range(i, n + 1):
            M[i][j] /= d
        for r in range(n):
            if r != i and M[r][i] != 0:
                f = M[r][i]
                for j in range(i, n + 1):
                    M[r][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def build_features(header, rows, feat_idx):
    cols = []
    for c in feat_idx:
        vals = [r[c] if c < len(r) else "?" for r in rows]
        known = [v for v in vals if v != "?"]
        if known and all(isnum(v) for v in known):
            nums = [float(v) for v in known]
            m = sum(nums) / len(nums)
            sd = math.sqrt(sum((x - m) ** 2 for x in nums) / len(nums)) or 1.0
            cols.append([((float(v) if v != "?" else m) - m) / sd for v in vals])
        else:
            cats = sorted(set(known))
            for cv in cats:
                cols.append([1.0 if v == cv else 0.0 for v in vals])
    n = len(rows)
    return [[col[i] for col in cols] for i in range(n)]


def ridge_fit(X, y, lam=1.0):
    d = len(X[0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    ym = sum(y) / len(y)
    for xi, yi in zip(X, y):
        for i in range(d):
            if xi[i] == 0:
                continue
            b[i] += xi[i] * (yi - ym)
            for j in range(d):
                A[i][j] += xi[i] * xi[j]
    for i in range(d):
        A[i][i] += lam
    w = solve(A, b)
    return w, ym


def knn_pred(X, y, x, k=5):
    ds = []
    for xi, yi in zip(X, y):
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(xi, x)))
        ds.append((d, yi))
    ds.sort(key=lambda t: t[0])
    nb = ds[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in nb]
    return sum(w * v for w, (_, v) in zip(ws, nb)) / sum(ws)


def main():
    path = sys.argv[1]
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goals and i not in ignore]
    X = build_features(header, rows, feat_idx)

    def unknown(r):
        return all((r[g] if g < len(r) else "?") == "?" for g in goals)

    targets = [i for i, r in enumerate(rows) if unknown(r)]
    for e in extra:
        if 0 <= e < len(rows) and e not in targets:
            targets.append(e)
    guesses = {}
    for g in goals:
        tr = [i for i, r in enumerate(rows)
              if i not in targets and g < len(r) and isnum(r[g])]
        if not tr:
            continue
        Xt = [X[i] for i in tr]
        yt = [float(rows[i][g]) for i in tr]
        w, ym = ridge_fit(Xt, yt)
        for t in targets:
            lin = ym + sum(a * b for a, b in zip(w, X[t]))
            kn = knn_pred(Xt, yt, X[t])
            p = 0.5 * lin + 0.5 * kn
            lo, hi = min(yt), max(yt)
            p = max(lo, min(hi, p))
            guesses.setdefault(str(t), {})[header[g]] = p
    for t, d in guesses.items():
        for k, v in d.items():
            print("Row %s: estimated %s = %.4f" % (t, k, v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
