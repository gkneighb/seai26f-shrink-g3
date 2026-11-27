import sys, csv, json


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        d = M[i][i] or 1e-12
        for j in range(i, n + 1):
            M[i][j] /= d
        for r in range(n):
            if r != i and M[r][i]:
                f = M[r][i]
                for j in range(i, n + 1):
                    M[r][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def fmt(v):
    return int(v) if abs(v - round(v)) < 1e-9 else round(v, 4)


def main():
    header, data = load(sys.argv[1])
    ridx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ri = header.index("RISKS-")
    inputs = []
    for i, h in enumerate(header):
        if i in goals or h.endswith("X") or not h[0].isupper():
            continue
        vals = [num(r[i]) for r in data if i < len(r)]
        if sum(v is not None for v in vals) < len(data) * 0.5:
            continue
        inputs.append(i)
    # keep rows with valid risk
    valid = [k for k, r in enumerate(data) if num(r[ri]) is not None]
    med = {}
    for i in inputs:
        v = sorted(num(r[i]) for r in data if num(r[i]) is not None)
        med[i] = v[len(v) // 2]

    def val(r, i):
        v = num(r[i])
        return med[i] if v is None else v

    stats = {}
    for i in inputs:
        v = [val(data[k], i) for k in valid]
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5 or 1.0
        stats[i] = (m, sd, min(v), max(v))
    risks = [num(data[k][ri]) for k in valid]
    order = sorted(risks, reverse=True)
    nq = max(1, len(order) // 4)
    thr = order[nq - 1]
    row = data[ridx]
    cur = num(row[ri])
    print(f"Riskiest quarter: RISKS- >= {thr:.4g} ({nq} rows). Row {ridx} has RISKS- = {cur}")
    if cur is None or cur < thr:
        print("This plan is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    # ridge regression
    p = len(inputs) + 1
    X = [[1.0] + [(val(data[k], i) - stats[i][0]) / stats[i][1] for i in inputs] for k in valid]
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for x, y in zip(X, risks):
        for a in range(p):
            b[a] += x[a] * y
            for c in range(p):
                A[a][c] += x[a] * x[c]
    for a in range(1, p):
        A[a][a] += 1.0
    w = solve(A, b)
    coef = {i: w[j + 1] / stats[i][1] for j, i in enumerate(inputs)}

    cands = {}
    for i in inputs:
        cands[i] = sorted(set(val(r, i) for r in data))

    def cost(i, new):
        lo, hi = stats[i][2], stats[i][3]
        return abs(new - val(row, i)) / ((hi - lo) or 1.0)

    def gain(i, new):
        return -coef[i] * (new - val(row, i))  # predicted risk reduction

    need = cur - thr + 1e-9
    best = None
    for i in inputs:
        for v in cands[i]:
            if v == val(row, i):
                continue
            if gain(i, v) >= need:
                c = cost(i, v)
                if best is None or c < best[0]:
                    best = (c, {i: v})
    if best is None:
        # greedy multi-change
        changes = {}
        remaining = need
        for _ in range(len(inputs)):
            bb = None
            for i in inputs:
                if i in changes:
                    continue
                for v in cands[i]:
                    if v == val(row, i):
                        continue
                    g = gain(i, v)
                    if g <= 0:
                        continue
                    c = cost(i, v)
                    score = min(g, remaining) / (c or 1e-9)
                    if bb is None or score > bb[0]:
                        bb = (score, i, v, g)
            if bb is None:
                break
            changes[bb[1]] = bb[2]
            remaining -= bb[3]
            if remaining <= 0:
                break
        best = (0, changes)
    out = {header[i]: fmt(v) for i, v in best[1].items()}
    for i, v in best[1].items():
        print(f"Change {header[i]} from {fmt(val(row, i))} to {fmt(v)}")
    print(f"Estimated RISKS- after change: {cur - sum(gain(i, v) for i, v in best[1].items()):.4g} (threshold {thr:.4g})")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
