import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        v = float(s)
        if math.isnan(v):
            return None
        return v
    except Exception:
        return None


def build(header, rows):
    ncol = len(header)
    ignore = [h.endswith("X") for h in header]
    goal = ncol - 1
    feats = []
    for j in range(ncol):
        if j == goal or ignore[j]:
            continue
        col = [x[j].strip() if j < len(x) else "?" for x in rows]
        vals = [num(c) if c != "?" else None for c in col]
        nonmiss = [c for c, v in zip(col, vals) if c != "?"]
        if all(num(c) is not None for c in nonmiss):
            xs = sorted(v for v in vals if v is not None)
            med = xs[len(xs) // 2] if xs else 0.0
            c = [v if v is not None else med for v in vals]
            m = sum(c) / len(c)
            sd = math.sqrt(sum((a - m) ** 2 for a in c) / len(c)) or 1.0
            feats.append([(a - m) / sd for a in c])
        else:
            cats = sorted(set(nonmiss))
            for k in cats:
                feats.append([1.0 if x == k else 0.0 for x in col])
    y = [num(x[goal]) if goal < len(x) and x[goal].strip() != "?" else None for x in rows]
    return feats, y


def expand(feats, n):
    base = feats
    cols = [[1.0] * n] + base[:]
    k = len(base)
    for i in range(k):
        for j in range(i, k):
            cols.append([base[i][r] * base[j][r] for r in range(n)])
    return [[c[r] for c in cols] for r in range(n)]


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        d = M[i][i]
        if abs(d) < 1e-12:
            continue
        for r in range(i + 1, n):
            f = M[r][i] / d
            if f:
                for c in range(i, n + 1):
                    M[r][c] -= f * M[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        d = M[i][i]
        if abs(d) < 1e-12:
            continue
        s = M[i][n] - sum(M[i][c] * x[c] for c in range(i + 1, n))
        x[i] = s / d
    return x


def fit(X, y, w, lam):
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for xi, yi, wi in zip(X, y, w):
        for i in range(p):
            v = wi * xi[i]
            if v == 0:
                continue
            Ai = A[i]
            for j in range(i, p):
                Ai[j] += v * xi[j]
            b[i] += v * yi
    for i in range(p):
        for j in range(i):
            A[i][j] = A[j][i]
        if i > 0:
            A[i][i] += lam
    return solve(A, b)


def analyze(path, only=None):
    header, rows = load(path)
    n = len(rows)
    feats, y = build(header, rows)
    X = expand(feats, n)
    idx = [i for i in range(n) if y[i] is not None]
    Xf = [X[i] for i in idx]
    yf = [y[i] for i in idx]
    w = [1.0] * len(idx)
    lam = 1.0
    beta = None
    for _ in range(6):
        beta = fit(Xf, yf, w, lam)
        res = [yy - sum(a * b for a, b in zip(xx, beta)) for xx, yy in zip(Xf, yf)]
        ab = sorted(abs(r) for r in res)
        mad = ab[len(ab) // 2] / 0.6745 or 1e-9
        c = 1.345 * mad
        w = [1.0 if abs(r) <= c else c / abs(r) for r in res]
    scores = {}
    for i, r in zip(idx, res):
        scores[i] = abs(r) / mad
    cand = list(scores)
    if only:
        cand = [i for i in cand if i in set(only)]
    cand.sort(key=lambda i: -scores[i])
    top = cand[:5]
    print("Rows whose bill is least consistent with their settings "
          "(robust quadratic fit residual, in robust sigmas):")
    for i in top:
        pred = y[i] - (y[i] - sum(a * b for a, b in zip(X[i], beta)))
        print(f"row {i}: bill={y[i]:.4g} expected={pred:.4g} score={scores[i]:.2f}")
    print("RESULT " + json.dumps({"strange": top}))


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    analyze(path, only or None)


if __name__ == "__main__":
    main()
