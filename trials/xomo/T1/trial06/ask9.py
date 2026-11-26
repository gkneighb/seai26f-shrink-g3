import csv
import json
import math
import sys


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def robust_z(v):
    m = median(v)
    mad = median([abs(x - m) for x in v])
    sc = 1.4826 * mad
    if sc < 1e-12:
        mean = sum(v) / len(v)
        sd = math.sqrt(sum((x - mean) ** 2 for x in v) / len(v)) or 1.0
        return [(x - m) / sd for x in v]
    return [(x - m) / sc for x in v]


def solve(A, b):
    n = len(b)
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
            if r != i:
                f = M[r][i]
                if f:
                    for j in range(i, n + 1):
                        M[r][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def ridge_residuals(X, y, lam=1.0):
    n = len(X)
    k = len(X[0]) + 1
    Z = [[1.0] + r for r in X]
    A = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for r, t in zip(Z, y):
        for i in range(k):
            b[i] += r[i] * t
            for j in range(k):
                A[i][j] += r[i] * r[j]
    for i in range(1, k):
        A[i][i] += lam
    w = solve(A, b)
    return [t - sum(wi * ri for wi, ri in zip(w, r)) for r, t in zip(Z, y)]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def analyze(path):
    header, rows = load(path)
    n = len(rows)
    feats, goals = [], []
    for i, h in enumerate(header):
        h = h.strip()
        if h.endswith("X"):
            continue
        if not h[0].isupper():
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
            continue
        feats.append(i)

    def col(i):
        out = []
        for r in rows:
            try:
                s = r[i].strip()
                out.append(None if s == "?" or s == "" else float(s))
            except (ValueError, IndexError):
                out.append(False)
        return out

    fcols = []
    for i in feats:
        c = col(i)
        if any(x is False for x in c):
            continue
        vals = [x for x in c if x is not None]
        if not vals:
            continue
        m = median(vals)
        c = [m if x is None else x for x in c]
        if max(c) == min(c):
            continue
        fcols.append(robust_z(c))
    gcols = []
    for i in goals:
        c = col(i)
        if any(x is False for x in c):
            continue
        vals = [x for x in c if x is not None]
        if not vals:
            continue
        m = median(vals)
        c = [m if x is None else x for x in c]
        if min(c) >= 0 and max(c) > 10 * (median(c) + 1e-9):
            c = [math.log1p(x) for x in c]
        gcols.append(c)

    # feature outlyingness
    fscore = [0.0] * n
    for c in fcols:
        for r in range(n):
            fscore[r] += min(c[r] ** 2, 25)
    if fcols:
        fscore = [s / len(fcols) for s in fscore]

    # goal outlyingness: marginal and regression residuals
    gscore = [0.0] * n
    X = [[c[r] for c in fcols] for r in range(n)]
    for g in gcols:
        gz = robust_z(g)
        for r in range(n):
            gscore[r] += min(gz[r] ** 2, 100) * 0.3
        if X and X[0] and n > len(X[0]) + 2:
            res = ridge_residuals(X, g)
            rz = robust_z(res)
            for r in range(n):
                gscore[r] += min(rz[r] ** 2, 200)
    if gcols:
        gscore = [s / len(gcols) for s in gscore]

    score = [gscore[r] + 0.5 * fscore[r] for r in range(n)]
    order = sorted(range(n), key=lambda r: -score[r])
    return order, score, gscore, fscore


def main():
    path = sys.argv[1]
    order, score, gscore, fscore = analyze(path)
    top = order[:5]
    print("Rows whose numbers fit their plan worst (goal values inconsistent with")
    print("the plan's inputs, plus unusual inputs):")
    for r in top:
        print("  row %d: score %.2f (goal misfit %.2f, input oddity %.2f)"
              % (r, score[r], gscore[r], fscore[r]))
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for r in extra:
        if 0 <= r < len(score):
            print("  requested row %d: score %.2f" % (r, score[r]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
