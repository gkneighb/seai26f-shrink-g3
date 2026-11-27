import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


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


def numeric_columns(header, rows):
    cols = []
    for j, name in enumerate(header):
        if name.endswith("X") or not name[:1].isupper():
            continue
        vals = []
        ok = True
        for r in rows:
            s = r[j].strip() if j < len(r) else "?"
            if s == "?" or s == "":
                vals.append(None)
                continue
            try:
                vals.append(float(s))
            except ValueError:
                ok = False
                break
        if ok and sum(v is not None for v in vals) > 2:
            cols.append((name, vals))
    return cols


def standardize(vals):
    known = [v for v in vals if v is not None]
    m = median(known)
    mean = sum(known) / len(known)
    sd = math.sqrt(sum((v - mean) ** 2 for v in known) / len(known)) or 1.0
    return [((m if v is None else v) - mean) / sd for v in vals], [v is None for v in vals]


def scores(cols, n):
    Z = []
    miss = []
    for name, vals in cols:
        z, m = standardize(vals)
        Z.append(z)
        miss.append(m)
    k = len(Z)
    total = [0.0] * n
    cnt = [0] * n
    per = [dict() for _ in range(n)]
    lam = 2.0
    for t in range(k):
        feats = [c for c in range(k) if c != t]
        p = len(feats)
        A = [[0.0] * p for _ in range(p)]
        b = [0.0] * p
        for i in range(n):
            if miss[t][i]:
                continue
            x = [Z[c][i] for c in feats]
            for a in range(p):
                b[a] += x[a] * Z[t][i]
                for c in range(p):
                    A[a][c] += x[a] * x[c]
        for a in range(p):
            A[a][a] += lam
        w = solve(A, b)
        res = []
        for i in range(n):
            pred = sum(w[a] * Z[feats[a]][i] for a in range(p))
            res.append(Z[t][i] - pred)
        idx = [i for i in range(n) if not miss[t][i]]
        rs = [res[i] for i in idx]
        med = median(rs)
        mad = median([abs(r - med) for r in rs]) * 1.4826
        if mad < 1e-9:
            mad = math.sqrt(sum((r - med) ** 2 for r in rs) / max(1, len(rs))) or 1.0
        for i in idx:
            z = min(abs(res[i] - med) / mad, 8.0)
            total[i] += z * z
            cnt[i] += 1
            per[i][cols[t][0]] = z
    return [total[i] / cnt[i] if cnt[i] else 0.0 for i in range(n)], per


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cols = numeric_columns(header, rows)
    n = len(rows)
    sc, per = scores(cols, n)
    order = sorted(range(n), key=lambda i: -sc[i])
    print("Rows whose numbers fit their plan least (residual outlier score, higher = stranger):")
    for i in order[:10]:
        worst = sorted(per[i].items(), key=lambda kv: -kv[1])[:3]
        print("row %d score %.2f; most off: %s" % (i, sc[i], ", ".join("%s(%.1f)" % kv for kv in worst)))
    extra = [int(a) for a in sys.argv[2:] if a.isdigit()]
    for i in extra:
        if 0 <= i < n:
            print("requested row %d score %.2f" % (i, sc[i]))
    print("RESULT " + json.dumps({"strange": order[:5]}))


if __name__ == "__main__":
    main()
