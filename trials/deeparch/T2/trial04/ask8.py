import sys
import json
import math
import statistics
from itertools import combinations

from ask1 import load, to_num

GOAL = "Aws-theano-"


def fmt(v):
    return int(v) if float(v).is_integer() else v


def knn_pred(X, goals, known, x, sds, k=5):
    ds = []
    for m in known:
        y = X[m]
        s = 0.0
        for j in range(len(x)):
            d = (x[j] - y[j]) / sds[j]
            s += d * d
        ds.append((math.sqrt(s / len(x)), m))
    ds.sort()
    ds = ds[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in ds]
    return sum(w * goals[m] for w, (_, m) in zip(ws, ds)) / sum(ws)


def cand_values(col):
    u = sorted(set(col))
    if len(u) > 8:
        s = sorted(col)
        u = sorted({s[min(len(s) - 1, int(i * len(s) / 8))] for i in range(8)} | {s[-1]})
    return u


def analyze(path, row):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    fi = [i for i in range(len(header)) if i != gi and i not in ignore]
    raw = [[to_num(r[i]) if i < len(r) else None for i in fi] for r in rows]
    means, sds, vals = [], [], []
    for j in range(len(fi)):
        good = [r[j] for r in raw if r[j] is not None]
        m = sum(good) / len(good) if good else 0.0
        sd = statistics.pstdev(good) if len(good) > 1 else 0.0
        means.append(m)
        sds.append(sd if sd > 0 else 1.0)
        vals.append(cand_values(good) if good else [m])
    X = [[(v if v is not None else means[j]) for j, v in enumerate(r)] for r in raw]
    goals = [to_num(r[gi]) if gi < len(r) else None for r in rows]
    allg = [g for g in goals if g is not None]
    if not allg or row < 0 or row >= len(rows):
        print("Cannot answer: no usable data or bad row.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    med = statistics.median(allg)
    known = [n for n, g in enumerate(goals) if g is not None and n != row]
    gd = {n: goals[n] for n in known}
    base = X[row]
    actual = goals[row]
    pbase = knn_pred(X, gd, known, base, sds)
    cur = actual if actual is not None else pbase
    print(f"Row {row}: bill {'%.4g' % actual if actual is not None else 'unknown'}, "
          f"model estimate {pbase:.4g}; typical (median) bill {med:.4g}")
    if cur < med:
        print("This config is already under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    options = []
    for j in range(len(fi)):
        opts = [v for v in vals[j] if v != base[j]]
        options.append(opts)

    def search(size):
        best = None
        fallback = None
        for combo in combinations(range(len(fi)), size):
            lists = [options[j] for j in combo]
            if any(not l for l in lists):
                continue
            stack = [[]]
            for l in lists:
                stack = [s + [v] for s in stack for v in l]
            for vs in stack:
                x = list(base)
                cost = 0.0
                for j, v in zip(combo, vs):
                    x[j] = v
                    cost += abs(v - base[j]) / sds[j]
                p = knn_pred(X, gd, known, x, sds)
                if fallback is None or p < fallback[0]:
                    fallback = (p, cost, combo, vs)
                if p < med and (best is None or cost < best[1]):
                    best = (p, cost, combo, vs)
        return best, fallback

    result = None
    fb = None
    for size in (1, 2):
        best, fallback = search(size)
        if fallback and (fb is None or fallback[0] < fb[0]):
            fb = fallback
        if best:
            result = best
            break
    if result is None:
        result = fb
        print("No small change was predicted to get under typical; "
              "showing the best change found.")
    if result is None:
        print("No change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    p, cost, combo, vs = result
    changes = {}
    for j, v in zip(combo, vs):
        name = header[fi[j]]
        changes[name] = fmt(v)
        print(f"  Change {name}: {fmt(base[j])} -> {fmt(v)}")
    print(f"Predicted bill after change: about {p:.4g} (typical {med:.4g}).")
    print("RESULT " + json.dumps({"changes": changes}))


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    analyze(sys.argv[1], int(sys.argv[2].replace(",", " ").split()[0]))


if __name__ == "__main__":
    main()
