import sys
import json
import csv
import math


def is_missing(v):
    return v is None or v.strip() == "?" or v.strip() == ""


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build_features(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    cats = {}
    X = []
    for r in rows:
        x = []
        for i in feats:
            v = r[i] if i < len(r) else "?"
            fv = to_float(v) if not is_missing(v) else None
            if fv is None and not is_missing(v):
                d = cats.setdefault(i, {})
                fv = float(d.setdefault(v, len(d)))
            x.append(fv)
        X.append(x)
    nf = len(feats)
    means, sds = [], []
    for j in range(nf):
        vals = [x[j] for x in X if x[j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if vals else 1.0
        means.append(m)
        sds.append(s if s > 1e-12 else 1.0)
    Z = [[((x[j] if x[j] is not None else means[j]) - means[j]) / sds[j]
          for j in range(nf)] for x in X]
    return goals, Z


def ridge_fit(Z, y, lam=1.0):
    n = len(Z)
    d = len(Z[0]) if Z else 0
    ym = sum(y) / n
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for z, t in zip(Z, y):
        for i in range(d):
            b[i] += z[i] * (t - ym)
            for j in range(d):
                A[i][j] += z[i] * z[j]
    for i in range(d):
        A[i][i] += lam
    w = solve(A, b)
    return w, ym


def knn_pred(Ztr, ytr, z, k=5):
    ds = []
    for t, y in zip(Ztr, ytr):
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(t, z)))
        ds.append((d, y))
    ds.sort(key=lambda p: p[0])
    top = ds[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in top]
    return sum(w * y for w, (_, y) in zip(ws, top)) / sum(ws)


def predict(path, wanted=None):
    header, rows = load(path)
    goals, Z = build_features(header, rows)
    if wanted is None:
        wanted = [i for i, r in enumerate(rows)
                  if goals and all(i2 >= len(r) or is_missing(r[i2]) for i2 in goals)]
    wanted_set = set(wanted)
    guesses = {}
    for g in goals:
        tr = [i for i, r in enumerate(rows)
              if i not in wanted_set and g < len(r) and not is_missing(r[g])
              and to_float(r[g]) is not None]
        if not tr:
            continue
        Ztr = [Z[i] for i in tr]
        ytr = [float(rows[i][g]) for i in tr]
        w, ym = ridge_fit(Ztr, ytr)
        for i in wanted:
            z = Z[i]
            lin = ym + sum(a * b for a, b in zip(w, z))
            kn = knn_pred(Ztr, ytr, z)
            p = 0.5 * lin + 0.5 * kn
            lo, hi = min(ytr), max(ytr)
            p = max(lo, min(hi, p))
            guesses.setdefault(str(i), {})[header[g]] = p
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    wanted = None
    if len(sys.argv) > 2:
        wanted = [int(a) for a in sys.argv[2:]]
    guesses = predict(sys.argv[1], wanted)
    for r, d in guesses.items():
        for k, v in d.items():
            print("Row %s: estimated %s = %.4f" % (r, k, v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
