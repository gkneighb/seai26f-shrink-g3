import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def build(header, rows):
    gi = len(header) - 1
    feats = [i for i in range(len(header) - 1)
             if not header[i].endswith("X")]
    n = len(rows)
    y = [num(r[gi]) if gi < len(r) else None for r in rows]
    cols = []
    for i in feats:
        raw = [r[i].strip() if i < len(r) else "?" for r in rows]
        vals = [num(s) if s != "?" else None for s in raw]
        if sum(v is not None for v in vals) >= 0.9 * n:
            med = median([v for v in vals if v is not None])
            v = [x if x is not None else med for x in vals]
            m = sum(v) / n
            sd = math.sqrt(sum((a - m) ** 2 for a in v) / n) or 1.0
            z = [(a - m) / sd for a in v]
            cols.append(z)
            cols.append([a * a for a in z])
            distinct = sorted(set(v))
            if len(distinct) <= 10:
                for d in distinct[1:]:
                    cols.append([1.0 if a == d else 0.0 for a in v])
        else:
            distinct = sorted(set(raw))
            for d in distinct[1:]:
                cols.append([1.0 if a == d else 0.0 for a in raw])
    X = [[1.0] + [c[k] for c in cols] for k in range(n)]
    return X, y


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            M[c][c] = 1e-12
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            if f:
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / M[i][i]
    return x


def fit(X, y, w, lam=1.0):
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for xi, yi, wi in zip(X, y, w):
        for a in range(p):
            xa = xi[a] * wi
            if xa:
                b[a] += xa * yi
                Aa = A[a]
                for c in range(p):
                    Aa[c] += xa * xi[c]
    for a in range(1, p):
        A[a][a] += lam
    return solve(A, b)


def scores(header, rows):
    X, y = build(header, rows)
    idx = [i for i, v in enumerate(y) if v is not None]
    Xs = [X[i] for i in idx]
    ys = [y[i] for i in idx]
    w = [1.0] * len(idx)
    beta = None
    for _ in range(8):
        beta = fit(Xs, ys, w)
        res = [yi - sum(a * b for a, b in zip(xi, beta))
               for xi, yi in zip(Xs, ys)]
        mad = median([abs(r) for r in res]) * 1.4826 or 1e-9
        k = 1.345 * mad
        w = [1.0 if abs(r) <= k else k / abs(r) for r in res]
    sc = {i: abs(r) / mad for i, r in zip(idx, res)}
    rs = {i: r for i, r in zip(idx, res)}
    return sc, rs, ys


def main():
    path = sys.argv[1]
    header, rows = load(path)
    sc, rs, ys = scores(header, rows)
    order = sorted(sc, key=lambda i: -sc[i])
    top = order[:5]
    print("Rows whose bill fits their settings worst (robust model residuals):")
    for i in top:
        print(f"row {i}: bill={rows[i][-1]} residual={rs[i]:.4g} score={sc[i]:.2f}")
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for i in extra:
        if i in sc:
            print(f"requested row {i}: residual={rs[i]:.4g} score={sc[i]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
