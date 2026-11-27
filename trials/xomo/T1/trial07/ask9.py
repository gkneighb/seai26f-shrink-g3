import csv
import sys
import json
import math


def inv(M):
    n = len(M)
    A = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        d = A[c][c]
        if abs(d) < 1e-12:
            d = 1e-12
        A[c] = [v / d for v in A[c]]
        for r in range(n):
            if r != c:
                f = A[r][c]
                if f:
                    A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return [row[n:] for row in A]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def median(v):
    s = sorted(v)
    return s[len(s) // 2] if s else 0.0


def analyze(path):
    header, rows = load(path)
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X") or not h[0].isupper():
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            feats.append(i)

    def col(i):
        out = []
        for r in rows:
            try:
                out.append(float(r[i]))
            except (ValueError, IndexError):
                out.append(None)
        return out

    fcols = []
    for i in feats:
        c = col(i)
        known = [x for x in c if x is not None]
        if len(known) < len(c) * 0.5:
            continue
        m = median(known)
        c = [m if x is None else x for x in c]
        mu = sum(c) / len(c)
        sd = math.sqrt(sum((x - mu) ** 2 for x in c) / len(c))
        if sd < 1e-9:
            continue
        fcols.append([(x - mu) / sd for x in c])
    n = len(rows)
    X = [[1.0] + [fc[k] for fc in fcols] for k in range(n)]
    p = len(X[0])
    lam = 1.0
    XtX = [[sum(X[k][a] * X[k][b] for k in range(n)) + (lam if a == b and a > 0 else 0.0)
            for b in range(p)] for a in range(p)]
    Inv = inv(XtX)
    # hat diagonal
    h = []
    for k in range(n):
        xk = X[k]
        t = [sum(Inv[a][b] * xk[b] for b in range(p)) for a in range(p)]
        h.append(sum(xk[a] * t[a] for a in range(p)))
    scores = [0.0] * n
    detail = [[] for _ in range(n)]
    for g in goals:
        y = col(g)
        known = [v for v in y if v is not None]
        if not known:
            continue
        m = median(known)
        y = [m if v is None else v for v in y]
        Xty = [sum(X[k][a] * y[k] for k in range(n)) for a in range(p)]
        beta = [sum(Inv[a][b] * Xty[b] for b in range(p)) for a in range(p)]
        res = []
        for k in range(n):
            pred = sum(beta[a] * X[k][a] for a in range(p))
            r = (y[k] - pred) / max(1 - h[k], 0.05)
            res.append(r)
        mu = sum(res) / n
        sd = math.sqrt(sum((r - mu) ** 2 for r in res) / n) or 1.0
        for k in range(n):
            z = (res[k] - mu) / sd
            scores[k] += z * z
            detail[k].append((header[g], round(z, 2)))
    order = sorted(range(n), key=lambda k: -scores[k])
    return order, scores, detail


def main():
    path = sys.argv[1]
    order, scores, detail = analyze(path)
    top = order[:5]
    print("Rows whose goal values least fit their inputs (leave-one-out regression residuals):")
    for k in top:
        print(f"row {k}: score {math.sqrt(scores[k]):.2f}; z by goal: {detail[k]}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
