import sys
import csv
import json
import math


def num(s):
    try:
        v = float(s)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def build(header, rows):
    gi = len(header) - 1
    y = [num(r[gi]) if gi < len(r) else None for r in rows]
    cols = []
    for j in range(gi):
        if header[j].endswith("X"):
            continue
        vals = [(r[j].strip() if j < len(r) else "?") for r in rows]
        cols.append(vals)
    feats = [[] for _ in rows]
    for vals in cols:
        nums = [num(v) if v != "?" else None for v in vals]
        distinct = sorted(set(v for v in vals if v != "?"))
        allnum = all(n is not None for v, n in zip(vals, nums) if v != "?")
        if allnum and any(n is not None for n in nums):
            present = [n for n in nums if n is not None]
            m = sum(present) / len(present)
            sd = math.sqrt(sum((p - m) ** 2 for p in present) / len(present)) or 1.0
            z = [((n if n is not None else m) - m) / sd for n in nums]
            for i, v in enumerate(z):
                feats[i].append(v)
                feats[i].append(v * v)
            if len(distinct) <= 12:
                for d in distinct:
                    for i, v in enumerate(vals):
                        feats[i].append(1.0 if v == d else 0.0)
        else:
            for d in distinct:
                for i, v in enumerate(vals):
                    feats[i].append(1.0 if v == d else 0.0)
    return feats, y


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            M[c][c] = 1e-12
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            if f:
                for k in range(c, n + 1):
                    M[i][k] -= f * M[c][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][k] * x[k] for k in range(i + 1, n))
        x[i] = s / M[i][i]
    return x


def fit_scores(feats, y):
    idx = [i for i, v in enumerate(y) if v is not None]
    X = [[1.0] + feats[i] for i in idx]
    t = [y[i] for i in idx]
    p = len(X[0])
    w = [1.0] * len(idx)
    lam = 1e-2
    res = [0.0] * len(idx)
    for _ in range(15):
        A = [[0.0] * p for _ in range(p)]
        b = [0.0] * p
        for r, row in enumerate(X):
            wr = w[r]
            for a in range(p):
                ra = row[a] * wr
                if ra:
                    Aa = A[a]
                    for c in range(p):
                        Aa[c] += ra * row[c]
                    b[a] += ra * t[r]
        for a in range(1, p):
            A[a][a] += lam
        beta = solve(A, b)
        res = [t[r] - sum(beta[k] * X[r][k] for k in range(p)) for r in range(len(idx))]
        s = sorted(abs(e) for e in res)
        mad = s[len(s) // 2] * 1.4826 or 1e-9
        c = 1.345 * mad
        w = [1.0 if abs(e) <= c else c / abs(e) for e in res]
    scores = {idx[r]: abs(res[r]) / mad for r in range(len(idx))}
    signed = {idx[r]: res[r] for r in range(len(idx))}
    return scores, signed


def main():
    header, rows = load(sys.argv[1])
    feats, y = build(header, rows)
    scores, signed = fit_scores(feats, y)
    order = sorted(scores, key=lambda i: -scores[i])
    top = order[:5]
    print("Rows whose bill fits their settings worst (robust regression residuals):")
    for i in top:
        d = "higher" if signed[i] > 0 else "lower"
        print(f"row {i}: bill {y[i]} is {d} than expected by {abs(signed[i]):.4g} ({scores[i]:.1f} robust sigmas)")
    for a in sys.argv[2:]:
        try:
            i = int(a)
            if i in scores:
                print(f"row {i}: score {scores[i]:.2f}")
        except ValueError:
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
