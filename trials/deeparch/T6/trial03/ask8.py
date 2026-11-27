import sys, json
from itertools import combinations
from ezr import Tbl, csv
from ask2 import isnum, spans, predict


def load(file):
    return Tbl(csv(file))


def cost(sp, c, old, new):
    if isnum(old) and isnum(new) and c.at in sp:
        lo, hi = sp[c.at]
        return abs(new - old) / ((hi - lo) or 1)
    return 1.0


def solve(t, idx):
    y = t.cols.y[0]
    allv = sorted(r[y.at] for r in t.rows if isnum(r[y.at]))
    med = allv[len(allv) // 2]
    row = t.rows[idx]
    train = [r for i, r in enumerate(t.rows) if i != idx and isnum(r[y.at])]
    sp = spans(t, train or t.rows)
    cur = row[y.at] if isnum(row[y.at]) else predict(t, sp, train, row, y)
    if cur <= med:
        return med, cur, cur, {}, True
    cands = []
    for c in t.cols.x:
        vals = sorted({r[c.at] for r in train if r[c.at] != "?"}, key=str)
        for v in vals:
            if v != row[c.at]:
                cands.append((c, v))

    def pred(changes):
        r = list(row)
        for c, v in changes:
            r[c.at] = v
        return predict(t, sp, train, r, y)

    def price(changes):
        return (len(changes), sum(cost(sp, c, row[c.at], v) for c, v in changes))

    singles = [(pred([cv]), cv) for cv in cands]
    ok = [([cv], p) for p, cv in singles if p < med]
    best = None
    if ok:
        best = min(ok, key=lambda x: price(x[0]))
    else:
        singles.sort(key=lambda x: x[0])
        top = [cv for _, cv in singles[:40]]
        for depth in (2, 3):
            found = []
            if depth == 2:
                combos = combinations(top[:40], 2)
            else:
                combos = combinations(top[:18], 3)
            for combo in combos:
                if len({c.at for c, _ in combo}) < depth:
                    continue
                p = pred(list(combo))
                if p < med:
                    found.append((list(combo), p))
            if found:
                best = min(found, key=lambda x: price(x[0]))
                break
    if best is None:
        # fallback: move toward the nearest cheap known row
        cheap = [r for r in train if r[y.at] < med]
        near = min(cheap, key=lambda r: t.distx(row, r))
        ch = [(c, near[c.at]) for c in t.cols.x if near[c.at] != row[c.at]]
        return med, cur, near[y.at], {c.name: v for c, v in ch}, False
    ch, p = best
    return med, cur, p, {c.name: v for c, v in ch}, True


def main(argv):
    t = load(argv[0])
    idx = int(argv[1])
    y = t.cols.y[0]
    med, cur, p, changes, ok = solve(t, idx)
    print("Row %d: %s = %.4g; typical (median) run = %.4g" % (idx, y.name, cur, med))
    if not changes:
        print("This config is not above the typical run; no change needed.")
    else:
        print("Smallest knob change to get under the typical bill:")
        for k, v in changes.items():
            print("  %s: %s -> %s" % (k, t.rows[idx][t.cols.names.index(k)], v))
        print("Predicted %s after change: %.4g%s"
              % (y.name, p, "" if ok else " (nearest cheap known run; model found no smaller fix)"))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1:])
