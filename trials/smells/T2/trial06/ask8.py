import sys
import json

from ask1 import load, to_num
from ask2 import num, train_logreg


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def run(header, rows, t):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    stats = {}
    colvals = {}
    for i in feats:
        nums = [num(r[i]) for r in rows if i < len(r)]
        nums = [v for v in nums if v is not None]
        lo = min(nums) if nums else 0.0
        hi = max(nums) if nums else 1.0
        mean = sum(nums) / len(nums) if nums else 0.0
        stats[i] = (lo, hi if hi > lo else lo + 1, mean)
        u = sorted(set(nums))
        if len(u) > 40:
            u = sorted(set(u[int(q * (len(u) - 1) / 40)] for q in range(41)))
        colvals[i] = u

    def raw(r):
        out = []
        for i in feats:
            v = num(r[i]) if i < len(r) else None
            out.append(stats[i][2] if v is None else v)
        return out

    def vec(x):
        return [(v - stats[i][0]) / (stats[i][1] - stats[i][0])
                for v, i in zip(x, feats)]

    models = []
    for g in goals:
        X, y = [], []
        for k, r in enumerate(rows):
            if k == t:
                continue
            v = to_num(r[g]) if g < len(r) else None
            if v is None:
                continue
            X.append(vec(raw(r)))
            y.append(1 if v > 0 else 0)
        if X:
            m, c = train_logreg(X, y)
        else:
            m, c = None, 0
        models.append((m, c))

    def zmax(x):
        v = vec(x)
        worst = -1e9
        for m, c in models:
            if m is None:
                z = 30.0 if c else -30.0
            else:
                w, b = m
                z = b + sum(a * bb for a, bb in zip(w, v))
            worst = max(worst, z)
        return worst

    x0 = raw(rows[t])
    cur = list(x0)
    if zmax(cur) < 0:
        return {}
    # single-feature search
    best = None
    for j, i in enumerate(feats):
        lo, hi, _ = stats[i]
        for v in colvals[i]:
            if v == x0[j]:
                continue
            x = list(x0)
            x[j] = v
            if zmax(x) < 0:
                cost = abs(v - x0[j]) / (hi - lo)
                if best is None or cost < best[0]:
                    best = (cost, j, v)
    if best:
        return {header[feats[best[1]]]: fmt(best[2])}
    # greedy multi-feature
    for _ in range(12):
        z0 = zmax(cur)
        bestc = None
        for j, i in enumerate(feats):
            lo, hi, _ = stats[i]
            for v in colvals[i]:
                if v == cur[j]:
                    continue
                x = list(cur)
                x[j] = v
                gain = z0 - zmax(x)
                if gain <= 0:
                    continue
                cost = abs(v - cur[j]) / (hi - lo)
                ratio = gain / (cost + 1e-9)
                if bestc is None or ratio > bestc[0]:
                    bestc = (ratio, j, v)
        if not bestc:
            break
        cur[bestc[1]] = bestc[2]
        if zmax(cur) < 0:
            break
    # prune
    for j in range(len(feats)):
        if cur[j] != x0[j]:
            x = list(cur)
            x[j] = x0[j]
            if zmax(x) < 0:
                cur = x
    return {header[feats[j]]: fmt(cur[j])
            for j in range(len(feats)) if cur[j] != x0[j]}


def main():
    header, rows = load(sys.argv[1])
    t = int(sys.argv[2])
    changes = run(header, rows, t)
    if changes:
        print(f"Smallest change to un-flag row {t} (model-based):")
        for k, v in changes.items():
            print(f"- set {k} to {v}")
    else:
        print(f"No change found/needed for row {t}.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
