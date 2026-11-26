import json
import sys
import statistics
from itertools import combinations

from ask1 import load
from ask2 import to_float, build_model, predict

GOAL = "Aws-theano-"
MAXCAND = 8
K = 5


def candidates(rows, j, train_idx):
    seen = {}
    for i in train_idx:
        if j < len(rows[i]):
            s = rows[i][j].strip()
            x = to_float(s)
            if x is not None:
                seen[x] = s
    xs = sorted(seen)
    if len(xs) > MAXCAND:
        step = (len(xs) - 1) / (MAXCAND - 1)
        xs = sorted(set(xs[int(round(k * step))] for k in range(MAXCAND)))
    return [(x, seen[x]) for x in xs]


def fmt(x):
    return int(x) if float(x).is_integer() else x


def run(path, row):
    header, rows = load(path)
    gi = header.index(GOAL)
    feats, train, targets, ranges = build_model(header, rows, gi)
    allv = [v for _, v in train]
    if not allv:
        print("No known bills to learn from.")
        return {}
    med = statistics.median(allv)
    cur = None
    s = rows[row][gi].strip() if gi < len(rows[row]) else "?"
    if s not in ("?", ""):
        cur = to_float(s)
    tr = [t for t in train if t[0] != row]
    k = min(K, len(tr))
    est = False
    if cur is None:
        cur = predict(rows[row], rows, tr, feats, ranges, k=k)
        est = True
    print(f"Row {row}: bill {cur:.6g}{' (estimated)' if est else ''}; typical (median) bill {med:.6g}")
    if cur <= med:
        print("This config is already at or under the typical bill; no change needed.")
        return {}
    base = list(rows[row])
    train_idx = [i for i, _ in tr]
    cands = {}
    for j in feats:
        cs = candidates(rows, j, train_idx)
        cur_x = to_float(base[j]) if j < len(base) else None
        rg = ranges.get(j)
        opts = []
        for x, sx in cs:
            if cur_x is not None and x == cur_x:
                continue
            if cur_x is None:
                cost = 1.0
            elif rg:
                cost = abs(x - cur_x) / rg[1]
            else:
                cost = 1.0
            opts.append((cost, x, sx))
        cands[j] = opts

    def pred_with(changes):
        r = list(base)
        for j, sx in changes:
            r[j] = sx
        return predict(r, rows, tr, feats, ranges, k=k)

    best = None
    bestsingle = None
    for j in feats:
        for cost, x, sx in cands[j]:
            p = pred_with([(j, sx)])
            if bestsingle is None or p < bestsingle[0]:
                bestsingle = (p, [(j, x, sx)])
            if p < med and (best is None or cost < best[0]):
                best = (cost, p, [(j, x, sx)])
    if best is None:
        for a, b in combinations(feats, 2):
            for ca, xa, sa in cands[a]:
                for cb, xb, sb in cands[b]:
                    c = ca + cb
                    if best is not None and c >= best[0]:
                        continue
                    p = pred_with([(a, sa), (b, sb)])
                    if p < med:
                        best = (c, p, [(a, xa, sa), (b, xb, sb)])
    changes = {}
    if best is None:
        if bestsingle is None:
            print("No change found.")
            return {}
        p, ch = bestsingle
        print("No small change is predicted to get under the typical bill; "
              "best single change shown.")
    else:
        _, p, ch = best
    for j, x, sx in ch:
        changes[header[j]] = fmt(x)
        print(f"Change {header[j]}: {base[j].strip()} -> {sx}")
    print(f"Predicted bill after change: {p:.6g} (typical {med:.6g})")
    return changes


def main(argv):
    row = int(argv[2])
    changes = run(argv[1], row)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv)
