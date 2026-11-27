import sys, csv, json, math, itertools


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fmt(v):
    return int(v) if float(v).is_integer() else v


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(M[k][i]))
        M[i], M[p] = M[p], M[i]
        d = M[i][i] or 1e-12
        for j in range(i, n + 1):
            M[i][j] /= d
        for k in range(n):
            if k != i and M[k][i] != 0:
                f = M[k][i]
                for j in range(i, n + 1):
                    M[k][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goal = len(header) - 1
    cols = list(range(goal))
    data = [[num(x[c]) if c < len(x) else None for c in range(len(header))] for x in rows]
    ys = sorted(d[goal] for d in data if d[goal] is not None)
    n = len(ys)
    med = ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2
    row = data[idx]
    cur = row[goal]
    print(f"Median {header[goal]}: {med:.6g}; row {idx} cost: {cur}")
    if cur is None or cur <= med:
        print("This config is already at or under the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    # impute
    meds = {}
    for c in cols:
        v = sorted(d[c] for d in data if d[c] is not None)
        meds[c] = v[len(v) // 2] if v else 0.0
    X = [[(d[c] if d[c] is not None else meds[c]) for c in cols] for d in data]
    base = X[idx][:]
    lo = {c: min(x[c] for x in X) for c in cols}
    hi = {c: max(x[c] for x in X) for c in cols}
    rng = {c: (hi[c] - lo[c]) or 1.0 for c in cols}

    def feats(x):
        z = [(x[c] - lo[c]) / rng[c] * 2 - 1 for c in cols]
        return [1.0] + z + [t * t for t in z]

    tr = [(feats(X[i]), data[i][goal]) for i in range(len(X)) if data[i][goal] is not None]
    p = len(tr[0][0])
    lam = 0.05
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for f, y in tr:
        for i in range(p):
            b[i] += f[i] * y
            fi = f[i]
            for j in range(p):
                A[i][j] += fi * f[j]
    for i in range(1, p):
        A[i][i] += lam * len(tr)
    w = solve(A, b)

    def pred(x):
        return sum(a * c for a, c in zip(feats(x), w))

    res = [y - pred_f for (f, y), pred_f in ((t, sum(a * c for a, c in zip(t[0], w))) for t in tr)]
    sd = math.sqrt(sum(r * r for r in res) / len(res))
    margin = 0.3 * sd
    p0 = pred(base)
    offset = cur - p0  # local correction

    def cands(c, k):
        u = sorted(set(x[c] for x in X))
        if len(u) > k:
            u = [u[round(i * (len(u) - 1) / (k - 1))] for i in range(k)]
        return [v for v in u if v != base[c]]

    best = None
    fallback = (float("inf"), None)
    for k, kc in ((1, 40), (2, 14), (3, 8)):
        found = None
        cl = {c: cands(c, kc) for c in cols}
        for combo in itertools.combinations(cols, k):
            for vals in itertools.product(*(cl[c] for c in combo)):
                x = base[:]
                for c, v in zip(combo, vals):
                    x[c] = v
                pc = pred(x) + offset
                if pc < fallback[0]:
                    fallback = (pc, (combo, vals))
                if pc < med - margin:
                    dist = sum(abs(v - base[c]) / rng[c] for c, v in zip(combo, vals))
                    if found is None or dist < found[0]:
                        found = (dist, combo, vals, pc)
        if found:
            best = found
            break
    if best:
        _, combo, vals, pc = best
    else:
        pc = fallback[0]
        combo, vals = fallback[1]
    changes = {header[c]: fmt(v) for c, v in zip(combo, vals)}
    print(f"Smallest recommended change (estimated cost ~{pc:.6g}, below median {med:.6g}):")
    for c, v in zip(combo, vals):
        print(f"  {header[c]}: {fmt(base[c])} -> {fmt(v)}")
    if not best:
        print("Note: no change confidently reaches the target; this is the best estimate found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
