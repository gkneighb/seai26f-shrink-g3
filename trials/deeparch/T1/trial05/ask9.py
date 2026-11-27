import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        d = M[c][c]
        if abs(d) < 1e-12:
            continue
        for j in range(c, n + 1):
            M[c][j] /= d
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                for j in range(c, n + 1):
                    M[i][j] -= f * M[c][j]
    return [M[i][n] for i in range(n)]


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def analyse(path):
    header, rows = load(path)
    goal = None
    feats = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            if goal is None:
                goal = i
            continue
        feats.append(i)
    idx = [k for k, r in enumerate(rows) if len(r) > goal and num(r[goal]) is not None]
    y = [num(rows[k][goal]) for k in idx]
    if min(y) > 0:
        y = [math.log(v) for v in y]
    # feature matrix
    cols = []
    for c in feats:
        vals = [num(rows[k][c]) if len(rows[k]) > c else None for k in idx]
        ok = [v for v in vals if v is not None]
        if not ok:
            continue
        med = median(ok)
        vals = [v if v is not None else med for v in vals]
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
        cols.append([(v - m) / sd for v in vals])
    n = len(idx)
    X = []
    for i in range(n):
        row = [1.0]
        for c in cols:
            row.append(c[i])
        for c in cols:
            row.append(c[i] ** 2)
        for a in range(len(cols)):
            for b in range(a + 1, len(cols)):
                row.append(cols[a][i] * cols[b][i])
        X.append(row)
    p = len(X[0])
    lam = 1.0
    w = [1.0] * n
    res = [0.0] * n
    for _ in range(8):
        A = [[0.0] * p for _ in range(p)]
        bb = [0.0] * p
        for i in range(n):
            xi = X[i]
            wi = w[i]
            for a in range(p):
                if xi[a] == 0:
                    continue
                wx = wi * xi[a]
                bb[a] += wx * y[i]
                Aa = A[a]
                for b in range(p):
                    Aa[b] += wx * xi[b]
        for a in range(1, p):
            A[a][a] += lam
        beta = solve(A, bb)
        res = [y[i] - sum(beta[j] * X[i][j] for j in range(p)) for i in range(n)]
        s = 1.4826 * median([abs(r) for r in res]) or 1e-9
        w = [1.0 if abs(r) <= 1.5 * s else 1.5 * s / abs(r) for r in res]
    s = 1.4826 * median([abs(r) for r in res]) or 1e-9
    score = {idx[i]: abs(res[i]) / s for i in range(n)}
    order = sorted(score, key=lambda k: -score[k])
    return header, rows, goal, score, order, {idx[i]: res[i] for i in range(n)}


def main():
    path = sys.argv[1]
    header, rows, goal, score, order, res = analyse(path)
    print("Rows whose bill is most out of line with their settings "
          "(robust residual from a fitted model, in robust std units):")
    for k in order[:10]:
        print(f"  row {k}: bill={rows[k][goal]} score={score[k]:.2f} "
              f"({'higher' if res[k] > 0 else 'lower'} than expected)")
    for a in sys.argv[2:]:
        try:
            k = int(a)
        except ValueError:
            continue
        if k in score:
            print(f"  requested row {k}: score={score[k]:.2f}")
    top = order[:5]
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
