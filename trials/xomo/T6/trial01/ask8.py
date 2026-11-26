import sys
import json
from ezr import Tbl, Num, csv


def solve(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            continue
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                for c in range(i, n + 1):
                    M[r][c] -= f * M[i][c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0 for i in range(n)]


def main(path, picks=None):
    tbl = Tbl(csv(path))
    ri = [c.at for c in tbl.cols.y if c.name == "RISKS-"][0]
    rows = [r for r in tbl.rows if r[ri] != "?"]
    risks = sorted(r[ri] for r in rows)
    n = len(risks)
    q = max(1, n // 4)
    thr = risks[n - q]
    idx = int(picks[0])
    row = tbl.rows[idx]
    cols = [c for c in tbl.cols.x if isinstance(c, Num)]
    lo, hi, mu = {}, {}, {}
    for c in cols:
        v = [r[c.at] for r in tbl.rows if r[c.at] != "?"]
        lo[c.at], hi[c.at] = min(v), max(v)
        mu[c.at] = sum(v) / len(v)

    def rng(c):
        return (hi[c.at] - lo[c.at]) or 1

    def feat(r):
        f = [1.0]
        for c in cols:
            x = r[c.at]
            x = mu[c.at] if x == "?" else x
            f.append((x - lo[c.at]) / rng(c))
        return f

    X = [feat(r) for r in rows]
    Yv = [r[ri] for r in rows]
    k = len(X[0])
    A = [[sum(x[i] * x[j] for x in X) + (1e-3 * n if i == j and i > 0 else 0)
          for j in range(k)] for i in range(k)]
    b = [sum(x[i] * y for x, y in zip(X, Yv)) for i in range(k)]
    w = solve(A, b)
    pos = {c.at: i + 1 for i, c in enumerate(cols)}

    cur = row[ri]
    print("Row %d RISKS-=%s; riskiest quarter starts at %s" % (idx, cur, thr))
    cands = {}
    for c in cols:
        vals = sorted({r[c.at] for r in tbl.rows if r[c.at] != "?"})
        old = row[c.at]
        o = mu[c.at] if old == "?" else old
        opts = []
        for v in vals:
            if v == old:
                continue
            gain = w[pos[c.at]] * (v - o) / rng(c)
            cost = abs(v - o) / rng(c)
            opts.append((v, gain, cost))
        cands[c.at] = opts

    best = None
    for c in cols:
        for v, g, cost in cands[c.at]:
            if cur + g < thr and (best is None or cost < best[0]):
                best = (cost, {c.at: v})
    if best is None:
        flat = [(c.at, v, g, cost) for c in cols for v, g, cost in cands[c.at]
                if g < 0]
        for i in range(len(flat)):
            for j in range(i + 1, len(flat)):
                a, bb = flat[i], flat[j]
                if a[0] == bb[0]:
                    continue
                if cur + a[2] + bb[2] < thr:
                    cost = a[3] + bb[3]
                    if best is None or cost < best[0]:
                        best = (cost, {a[0]: a[1], bb[0]: bb[1]})
    if best is None:
        chosen, tot, pred = {}, 0, cur
        while pred >= thr:
            opt = None
            for c in cols:
                if c.at in chosen:
                    continue
                for v, g, cost in cands[c.at]:
                    if g < 0:
                        s = -g / (cost + 1e-9)
                        if opt is None or s > opt[0]:
                            opt = (s, c.at, v, g)
            if opt is None:
                break
            chosen[opt[1]] = opt[2]
            pred += opt[3]
        best = (0, chosen)

    names = {c.at: c.name for c in tbl.cols.all}
    changes = {names[a]: v for a, v in best[1].items()}
    for k_, v in changes.items():
        print("Change %s from %s to %s" % (k_, row[tbl.cols.all[[c.name for c in tbl.cols.all].index(k_)].at], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
