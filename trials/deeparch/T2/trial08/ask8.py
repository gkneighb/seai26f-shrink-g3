import json
import math
import sys
from itertools import combinations

from ask1 import load, to_num
from ask2 import goal_cols, feature_cols


def median(v):
    s = sorted(v)
    n = len(s)
    if not n:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def cand_values(vals, m):
    d = sorted(set(vals))
    if len(d) <= m:
        return d
    return sorted(set(d[min(len(d) - 1, (len(d) * k) // m)] for k in range(m)) | {d[-1]})


def main():
    header, rows = load(sys.argv[1])
    t = int(sys.argv[2])
    goals = goal_cols(header)
    goal = header.index("Aws-theano-")
    feats = feature_cols(header, goals)
    nf = len(feats)

    bills = {}
    for i, r in enumerate(rows):
        v = to_num(r[goal]) if goal < len(r) else None
        if v is not None:
            bills[i] = v
    med = median(list(bills.values()))

    raw = [[to_num(r[c]) if c < len(r) else None for c in feats] for r in rows]
    means, stds = [], []
    for j in range(nf):
        col = [x[j] for x in raw if x[j] is not None]
        if col:
            m = sum(col) / len(col)
            s = math.sqrt(sum((a - m) ** 2 for a in col) / len(col)) or 1.0
        else:
            m, s = 0.0, 1.0
        means.append(m)
        stds.append(s)

    def norm(x):
        return [((a if a is not None else means[j]) - means[j]) / stds[j]
                for j, a in enumerate(x)]

    train = [(norm(raw[i]), bills[i]) for i in bills if i != t]

    def pred(xn, k=5):
        d = sorted(((math.sqrt(sum((a - b) ** 2 for a, b in zip(xn, v))), y)
                    for v, y in train), key=lambda p: p[0])[:k]
        ws = [1.0 / (dd + 1e-6) for dd, _ in d]
        return sum(w * y for w, (_, y) in zip(ws, d)) / sum(ws)

    cur = bills.get(t)
    base = norm(raw[t])
    if cur is None:
        cur = pred(base)
        print(f"Row {t} has no bill; estimated {cur:.4g}")
    print(f"Row {t}: bill {cur:.4g}; typical (median) bill {med:.4g}")
    if cur <= med:
        print("This config is already at or under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    cands = []
    for j in range(nf):
        vals = [x[j] for x in raw if x[j] is not None]
        cur_v = raw[t][j]
        opts = []
        for v in cand_values(vals, 12):
            if cur_v is not None and v == cur_v:
                continue
            xn = (v - means[j]) / stds[j]
            cost = abs(v - (cur_v if cur_v is not None else means[j])) / stds[j]
            opts.append((v, xn, cost))
        cands.append(opts)

    best = None
    # single changes
    singles = []
    for j in range(nf):
        for v, xn, cost in cands[j]:
            x = list(base)
            x[j] = xn
            p = pred(x)
            singles.append((p, cost, j, v))
            if p < med and (best is None or cost < best[0]):
                best = (cost, p, {j: v})
    if best is None:
        # pairs among the most promising single changes per feature
        top = {}
        for p, cost, j, v in singles:
            if j not in top or p < top[j][0]:
                top[j] = (p, cost, j, v)
        for a, b in combinations(range(nf), 2):
            for va, xa, ca in cands[a]:
                for vb, xb, cb in cands[b]:
                    x = list(base)
                    x[a] = xa
                    x[b] = xb
                    p = pred(x)
                    if p < med and (best is None or ca + cb < best[0]):
                        best = (ca + cb, p, {a: va, b: vb})
    if best is None:
        # greedy fallback
        singles.sort()
        p, cost, j, v = singles[0]
        best = (cost, p, {j: v})
        print("No small change is predicted to get under; best single move shown.")

    cost, p, ch = best
    changes = {}
    for j, v in ch.items():
        v = int(v) if float(v).is_integer() else v
        changes[header[feats[j]]] = v
        print(f"  change {header[feats[j]]}: {raw[t][j]} -> {v}")
    print(f"Predicted bill after change ~ {p:.4g} (typical {med:.4g})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
