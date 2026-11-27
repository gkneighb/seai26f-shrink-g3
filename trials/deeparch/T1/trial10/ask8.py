import csv
import json
import sys
import itertools


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def solve(A, b):
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(M[k][i]))
        M[i], M[p] = M[p], M[i]
        piv = M[i][i]
        if abs(piv) < 1e-12:
            continue
        for k in range(i + 1, n):
            f = M[k][i] / piv
            if f:
                Mk, Mi = M[k], M[i]
                for j in range(i, n + 1):
                    Mk[j] -= f * Mi[j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
    return x


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    gi = len(header) - 1
    inputs = list(range(gi))
    ys = [num(r[gi]) if len(r) > gi and r[gi] != "?" else None for r in rows]
    valid = [y for y in ys if y is not None]
    med = median(valid)
    target = rows[idx]
    cur = ys[idx]
    print(f"Typical (median) {header[gi]}: {med:.6g}")
    print(f"Row {idx} {header[gi]}: {cur}")
    if cur is not None and cur <= med:
        print("This row is already at or below typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    # one-hot features
    vals = {}
    for c in inputs:
        vals[c] = sorted({r[c] for r in rows if r[c] != "?"})
    feat = {}
    d = 1
    for c in inputs:
        for v in vals[c]:
            feat[(c, v)] = d
            d += 1

    def vec(r):
        return [feat[(c, r[c])] for c in inputs if (c, r[c]) in feat]

    ym = sum(valid) / len(valid)
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for r, y in zip(rows, ys):
        if y is None:
            continue
        ix = [0] + vec(r)
        for i in ix:
            b[i] += y - ym
            Ai = A[i]
            for j in ix:
                Ai[j] += 1.0
    lam = 1.0
    for i in range(1, d):
        A[i][i] += lam
    A[0][0] += 1e-6
    w = solve(A, b)

    def eff(c, v):
        return w[feat[(c, v)]] if (c, v) in feat else 0.0

    base_pred = ym + w[0] + sum(eff(c, target[c]) for c in inputs)
    print(f"Model-estimated value for this row: {base_pred:.6g}")

    def dist(c, a, bb):
        x, y = num(a), num(bb)
        nums = [num(v) for v in vals[c]]
        if x is not None and y is not None and all(n is not None for n in nums):
            rg = (max(nums) - min(nums)) or 1.0
            return abs(x - y) / rg
        return 1.0

    # per-column options: (delta predicted, dist)
    opts = {}
    for c in inputs:
        o = []
        for v in vals[c]:
            if v != target[c]:
                o.append((v, eff(c, v) - eff(c, target[c]), dist(c, target[c], v)))
        opts[c] = o

    # use the model's offset relative to the actual value to be conservative
    start = cur if cur is not None else base_pred
    need = med - start  # delta must be < need (negative)
    best = None
    for k in (1, 2, 3):
        cands = []
        if k < 3:
            for cols in itertools.combinations(inputs, k):
                for combo in itertools.product(*[opts[c] for c in cols]):
                    dl = sum(x[1] for x in combo)
                    if dl < need:
                        cands.append((sum(x[2] for x in combo), dl, cols, combo))
        else:
            # greedy: add the most helpful changes
            best_each = []
            for c in inputs:
                if opts[c]:
                    best_each.append((min(opts[c], key=lambda x: x[1]), c))
            best_each.sort(key=lambda t: t[0][1])
            tot = 0
            cols, combo = [], []
            for o, c in best_each:
                tot += o[1]
                cols.append(c)
                combo.append(o)
                if tot < need:
                    cands.append((sum(x[2] for x in combo), tot, tuple(cols), tuple(combo)))
                    break
        if cands:
            best = min(cands, key=lambda t: (t[0], t[1]))
            break

    if best is None:
        print("No knob change found that gets this config under typical.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    _, dl, cols, combo = best
    changes = {}
    for c, o in zip(cols, combo):
        changes[header[c]] = o[0]
        print(f"Change {header[c]}: {target[c]} -> {o[0]}")
    print(f"Estimated new {header[gi]}: {start + dl:.6g} (typical {med:.6g})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
