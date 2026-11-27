import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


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
            if r != i and M[r][i] != 0:
                f = M[r][i]
                for j in range(i, n + 1):
                    M[r][j] -= f * M[i][j]
    return [M[i][n] for i in range(n)]


def main():
    path = sys.argv[1]
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, data = load(path)
    goal = header.index("RISKS-")
    skip = {"DATA", "KLOC"}
    inputs = []
    for i, h in enumerate(header):
        if h in skip or h[-1] in "+-" or h[-1] == "X":
            continue
        if not h[0].isupper():
            continue
        vals = [num(r[i]) for r in data if i < len(r)]
        if sum(v is not None for v in vals) < len(data) * 0.5:
            continue
        inputs.append(i)

    risks = [num(r[goal]) for r in data]
    valid = [k for k, v in enumerate(risks) if v is not None]
    srt = sorted(risks[k] for k in valid)
    q3 = srt[int(0.75 * (len(srt) - 1))]
    # top quarter: rows with the highest RISKS-
    cut_idx = len(srt) - max(1, len(srt) // 4)
    q3 = srt[cut_idx]

    means, ranges, sds = {}, {}, {}
    for i in inputs:
        v = [num(r[i]) for r in data if num(r[i]) is not None]
        means[i] = sum(v) / len(v)
        ranges[i] = (max(v) - min(v)) or 1.0
        sds[i] = (sum((x - means[i]) ** 2 for x in v) / len(v)) ** 0.5 or 1.0

    def feat(r):
        out = [1.0]
        for i in inputs:
            v = num(r[i])
            if v is None:
                v = means[i]
            out.append((v - means[i]) / sds[i])
        return out

    X = [feat(data[k]) for k in valid]
    y = [risks[k] for k in valid]
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for xr, yr in zip(X, y):
        for a in range(p):
            b[a] += xr[a] * yr
            for c in range(p):
                A[a][c] += xr[a] * xr[c]
    for a in range(1, p):
        A[a][a] += 1.0
    w = solve(A, b)
    coef = {i: w[k + 1] / sds[i] for k, i in enumerate(inputs)}

    row = data[target]
    cur_risk = num(row[goal])
    cur = {}
    for i in inputs:
        v = num(row[i])
        cur[i] = means[i] if v is None else v
    if cur_risk is None:
        cur_risk = w[0] + sum(coef[i] * (cur[i] - means[i]) for i in inputs)

    options = {}
    for i in inputs:
        vals = sorted({num(r[i]) for r in data if num(r[i]) is not None})
        opts = []
        for v in vals:
            if v != cur[i]:
                d = coef[i] * (v - cur[i])
                if d < 0:
                    opts.append((v, d, abs(v - cur[i]) / ranges[i]))
        options[i] = opts

    best = None
    cols = [i for i in inputs if options[i]]
    for i in cols:
        for v, d, c in options[i]:
            if cur_risk + d < q3:
                key = (1, c)
                if best is None or key < best[0]:
                    best = (key, {i: v}, cur_risk + d)
    if best is None:
        for a in range(len(cols)):
            for b2 in range(a + 1, len(cols)):
                i, j = cols[a], cols[b2]
                for v1, d1, c1 in options[i]:
                    for v2, d2, c2 in options[j]:
                        if cur_risk + d1 + d2 < q3:
                            key = (2, c1 + c2)
                            if best is None or key < best[0]:
                                best = (key, {i: v1, j: v2}, cur_risk + d1 + d2)
    if best is None:
        # greedy: take the best option from each column
        ch, tot = {}, cur_risk
        for i in cols:
            v, d, c = min(options[i], key=lambda t: t[1])
            ch[i] = v
            tot += d
        best = ((len(ch), 0), ch, tot)

    changes = {}
    for i, v in best[1].items():
        changes[header[i]] = int(v) if v == int(v) else v

    print(f"Row {target}: RISKS- = {cur_risk:.3f}; riskiest quarter starts at RISKS- >= {q3:.3f}")
    print("Smallest change suggested (estimated from a linear model fitted to the data):")
    for i, v in best[1].items():
        print(f"  {header[i]}: {cur[i]:g} -> {v:g}")
    print(f"Estimated RISKS- after change: {best[2]:.3f}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
