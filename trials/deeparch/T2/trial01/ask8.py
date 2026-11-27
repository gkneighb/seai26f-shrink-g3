import sys
import json
import itertools

from ask1 import load
from ask2 import num, build, vec, predict, GOAL
from ask5 import points_for


def fmt(v):
    return int(v) if v == int(v) else v


def solve(header, rows, idx):
    gi, feats, cols = build(header, rows)
    allys = [num(r[gi]) for r in rows if len(r) > gi]
    allys = sorted(y for y in allys if y is not None)
    if not allys:
        return None, None, None, {}
    med = allys[len(allys) // 2]
    train = []
    for i, r in enumerate(rows):
        if i == idx or len(r) <= gi:
            continue
        y = num(r[gi])
        if y is not None:
            train.append((vec(r, feats, cols), y))
    row = rows[idx]
    x0 = vec(row, feats, cols)
    cur = predict(x0, train) if train else med
    actual = num(row[gi]) if len(row) > gi else None
    base = actual if actual is not None else cur
    if base <= med or not train:
        return med, base, cur, {}

    cands = {}
    for p, j in enumerate(feats):
        vals = []
        for r in rows:
            v = num(r[j]) if len(r) > j else None
            if v is not None:
                vals.append(v)
        cur_v = num(row[j]) if len(row) > j else None
        pts = [v for v in points_for(vals, 30) if v != cur_v]
        cands[p] = pts

    def z(p, v):
        m, sd = cols[feats[p]]
        return (v - m) / sd

    best = None
    for size in (1, 2):
        pool = {}
        for p in range(len(feats)):
            pool[p] = cands[p] if size == 1 else points_for(cands[p], 12)
        found = []
        for combo in itertools.combinations(range(len(feats)), size):
            for vs in itertools.product(*[pool[p] for p in combo]):
                x = list(x0)
                cost = 0.0
                for p, v in zip(combo, vs):
                    x[p] = z(p, v)
                    cost += abs(x[p] - x0[p])
                g = predict(x, train)
                if g < med:
                    found.append((cost, g, combo, vs))
        if found:
            found.sort(key=lambda t: (t[0], t[1]))
            best = found[0]
            break
    if best is None:
        # fallback: greedy best pair by predicted bill
        bb = None
        for combo in itertools.combinations(range(len(feats)), 2):
            for vs in itertools.product(*[points_for(cands[p], 12) for p in combo]):
                x = list(x0)
                for p, v in zip(combo, vs):
                    x[p] = z(p, v)
                g = predict(x, train)
                if bb is None or g < bb[0]:
                    bb = (g, combo, vs)
        if bb is None:
            return med, base, cur, {}
        best = (0, bb[0], bb[1], bb[2])
    changes = {header[feats[p]]: fmt(v) for p, v in zip(best[2], best[3])}
    return med, base, best[1], changes


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2])
    header, rows = load(path)
    med, base, newpred, changes = solve(header, rows, idx)
    if med is None:
        print("No valid bills to compare against.")
    else:
        print("Typical (median) bill: %.4g" % med)
        print("Row %d bill: %.4g" % (idx, base))
        if not changes:
            print("No change needed or no change found.")
        else:
            for k, v in changes.items():
                old = rows[idx][header.index(k)]
                print("Change %s: %s -> %s" % (k, old, v))
            print("Predicted bill after change: %.4g (below median %.4g)"
                  % (newpred, med))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
