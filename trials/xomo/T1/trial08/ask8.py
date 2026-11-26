import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def main(path, idx):
    header, data = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = {i for i, h in enumerate(header) if h[-1] == "X"}
    ri = header.index("RISKS-")
    inputs = []
    for i, h in enumerate(header):
        if i in goals or i in ignore:
            continue
        if h[0].isupper():
            inputs.append(i)

    def num(s):
        try:
            return float(s)
        except Exception:
            return None

    n = len(data)
    risks = [num(r[ri]) for r in data]
    order = sorted(range(n), key=lambda k: -(risks[k] if risks[k] is not None else -1e9))
    q = max(1, n // 4)
    top = order[:q]
    thr = risks[top[-1]]
    row = data[idx]
    cur_risk = risks[idx]

    # column stats
    means, sds, lo, hi, vals = {}, {}, {}, {}, {}
    for j in inputs:
        v = [num(r[j]) for r in data if j < len(r) and num(r[j]) is not None]
        if not v:
            means[j], sds[j], lo[j], hi[j], vals[j] = 0, 1, 0, 1, []
            continue
        m = sum(v) / len(v)
        s = math.sqrt(sum((a - m) ** 2 for a in v) / len(v)) or 1.0
        means[j], sds[j], lo[j], hi[j] = m, s, min(v), max(v)
        vals[j] = sorted(set(v))

    def feat(r):
        out = []
        for j in inputs:
            x = num(r[j]) if j < len(r) else None
            if x is None:
                x = means[j]
            out.append((x - means[j]) / sds[j])
        return out

    # ridge regression
    use = [k for k in range(n) if risks[k] is not None]
    X = [[1.0] + feat(data[k]) for k in use]
    y = [risks[k] for k in use]
    p = len(inputs) + 1
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for xi, yi in zip(X, y):
        for a in range(p):
            b[a] += xi[a] * yi
            for c in range(p):
                A[a][c] += xi[a] * xi[c]
    for a in range(1, p):
        A[a][a] += 1.0
    M = [A[a] + [b[a]] for a in range(p)]
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c] or 1e-12
        for r in range(p):
            if r != c:
                f = M[r][c] / d
                if f:
                    for k in range(c, p + 1):
                        M[r][k] -= f * M[c][k]
    w = [M[a][p] / (M[a][a] or 1e-12) for a in range(p)]
    coef = {j: w[k + 1] / sds[j] for k, j in enumerate(inputs)}  # per raw unit

    x = {}
    for j in inputs:
        v = num(row[j]) if j < len(row) else None
        x[j] = v if v is not None else means[j]
    start = dict(x)
    pred0 = w[0] + sum(w[k + 1] * (x[j] - means[j]) / sds[j] for k, j in enumerate(inputs))
    pred = pred0
    target = pred0 - max(0.0, (cur_risk - thr)) - 1e-9  # need drop of at least this

    def cost(j, v):
        rng = (hi[j] - lo[j]) or 1.0
        return abs(v - start[j]) / rng

    # single-column change that suffices
    need = max(0.0, cur_risk - thr) + 1e-6
    best = None
    for j in inputs:
        for v in vals[j]:
            drop = -coef[j] * (v - x[j])
            if drop >= need:
                c = cost(j, v)
                if best is None or c < best[0]:
                    best = (c, j, v)
    changes = {}
    if best:
        changes[header[best[1]]] = best[2]
    else:
        drop_total = 0.0
        for _ in range(len(inputs)):
            if drop_total >= need:
                break
            cand = None
            for j in inputs:
                if header[j] in changes:
                    continue
                for v in vals[j]:
                    drop = -coef[j] * (v - x[j])
                    if drop <= 0:
                        continue
                    c = cost(j, v) or 1e-9
                    sc = drop / c
                    if cand is None or sc > cand[0]:
                        cand = (sc, j, v, drop)
            if not cand:
                break
            _, j, v, drop = cand
            changes[header[j]] = v
            x[j] = v
            drop_total += drop

    def fmt(v):
        return int(v) if float(v).is_integer() else v

    changes = {k: fmt(v) for k, v in changes.items()}
    print(f"Row {idx}: RISKS- = {cur_risk}; riskiest quarter starts at RISKS- >= {thr}.")
    if changes:
        print("Smallest recommended change (estimated from a linear model of the data):")
        for k, v in changes.items():
            print(f"  {k}: {row[header.index(k)]} -> {v}")
    else:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    main(sys.argv[1], idx)
