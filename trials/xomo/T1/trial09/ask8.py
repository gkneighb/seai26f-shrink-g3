import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            M[i][i] = 1e-12
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            for c in range(i, n + 1):
                M[r][c] -= f * M[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, data = load(path)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    risk_col = header.index("RISKS-")
    inputs = []
    for i, h in enumerate(header):
        if h in goals or h.endswith("X") or h == "DATA":
            continue
        if not h[0].isupper():
            continue
        inputs.append(i)
    table = [[num(r[i]) if i < len(r) else None for i in range(len(header))] for r in data]
    # impute
    stats = {}
    cols = []
    for i in inputs:
        vals = [r[i] for r in table if r[i] is not None]
        if not vals or max(vals) == min(vals):
            continue
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
        stats[i] = (mu, sd, min(vals), max(vals))
        cols.append(i)
    risks = [r[risk_col] for r in table]
    valid = [k for k, v in enumerate(risks) if v is not None]
    srt = sorted(risks[k] for k in valid)
    cut = srt[int(len(srt) * 0.75)] if srt else 0
    # ridge regression
    def feats(row):
        return [1.0] + [((row[i] if row[i] is not None else stats[i][0]) - stats[i][0]) / stats[i][1] for i in cols]
    X = [feats(table[k]) for k in valid]
    y = [risks[k] for k in valid]
    p = len(cols) + 1
    A = [[sum(x[a] * x[b] for x in X) + (1.0 if a == b and a > 0 else 0.0) for b in range(p)] for a in range(p)]
    bvec = [sum(x[a] * yy for x, yy in zip(X, y)) for a in range(p)]
    w = solve(A, bvec)

    def pred(row):
        return sum(a * b for a, b in zip(w, feats(row)))

    row = table[idx][:]
    actual = risks[idx]
    print(f"Row {idx}: RISKS- = {actual}; riskiest quarter starts at RISKS- >= {cut}")
    base = pred(row)
    target = cut
    changes = {}
    cur = row[:]
    cands = {i: sorted(set(r[i] for r in table if r[i] is not None)) for i in cols}
    # model-relative threshold: shift so model baseline matches actual
    offset = (actual - base) if actual is not None else 0.0

    def p2(r):
        return pred(r) + offset

    for _ in range(len(cols)):
        if p2(cur) < target:
            break
        best = None
        for i in cols:
            if i in changes:
                continue
            rng = stats[i][3] - stats[i][2]
            for v in cands[i]:
                if v == cur[i]:
                    continue
                t = cur[:]
                t[i] = v
                if p2(t) < target:
                    c = abs(v - (cur[i] if cur[i] is not None else v)) / rng
                    if best is None or c < best[0]:
                        best = (c, i, v)
        if best:
            changes[best[1]] = best[2]
            cur[best[1]] = best[2]
            break
        # greedy: biggest reduction per cost
        gb = None
        for i in cols:
            if i in changes:
                continue
            rng = stats[i][3] - stats[i][2]
            for v in cands[i]:
                t = cur[:]
                t[i] = v
                drop = p2(cur) - p2(t)
                c = abs(v - (cur[i] if cur[i] is not None else v)) / rng + 0.05
                if drop > 0 and (gb is None or drop / c > gb[0]):
                    gb = (drop / c, i, v)
        if not gb:
            break
        changes[gb[1]] = gb[2]
        cur[gb[1]] = gb[2]

    out = {}
    for i, v in changes.items():
        v = int(v) if float(v).is_integer() else v
        out[header[i]] = v
        old = row[i]
        print(f"Change {header[i]}: {old} -> {v}")
    print(f"Estimated RISKS- after change: {p2(cur):.2f} (threshold {cut})")
    if not out:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
