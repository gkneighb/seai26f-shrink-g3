import sys, json
from itertools import combinations
from ezr import csv, Tbl
from ask1 import load
from ask2 import predict, labelled


def cand_values(vals, k=10):
    d = sorted(set(vals), key=lambda v: (str(type(v)), v))
    if len(d) <= k:
        return d
    return [d[q * (len(d) - 1) // (k - 1)] for q in range(k)]


def main_logic(tbl, idx):
    y = tbl.cols.y[0]
    known = [(i, r) for i, r in enumerate(tbl.rows) if labelled(tbl, r)]
    ys = sorted(r[y.at] for _, r in known)
    med = ys[len(ys) // 2]
    row = tbl.rows[idx]
    cur = row[y.at]
    pool = [r for j, r in known if j != idx]
    if cur != "?" and cur <= med:
        return med, cur, {}, cur
    xs = tbl.cols.x
    vals = {c.at: cand_values([r[c.at] for r in tbl.rows if r[c.at] != "?"])
            for c in xs}

    def pred(new):
        r = list(row)
        for at, v in new.items():
            r[at] = v
        return predict(tbl, r, pool)[y.name]

    def cost(new):
        return sum(tbl.cols.all[at].dist(row[at], v) for at, v in new.items())

    # single-knob changes, then pairs
    for size in (1, 2):
        best = None
        for cs in combinations(xs, size):
            lists = [[v for v in vals[c.at] if v != row[c.at]] for c in cs]
            if size == 1:
                combos = [{cs[0].at: v} for v in lists[0]]
            else:
                combos = [{cs[0].at: a, cs[1].at: b}
                          for a in lists[0] for b in lists[1]]
            for new in combos:
                p = pred(new)
                if p < med:
                    k = (cost(new), p)
                    if best is None or k < best[0]:
                        best = (k, new, p)
        if best:
            return med, cur, best[1], best[2]
    # fallback: nearest real cheaper row
    under = [r for j, r in known if j != idx and r[y.at] < med]
    if under:
        r = min(under, key=lambda r: tbl.distx(row, r))
        new = {c.at: r[c.at] for c in xs if r[c.at] != row[c.at]}
        return med, cur, new, r[y.at]
    return med, cur, {}, cur


def main(argv):
    tbl = load(argv[1])
    idx = int(argv[2])
    y = tbl.cols.y[0]
    med, cur, new, p = main_logic(tbl, idx)
    names = tbl.cols.names
    print("Row %d bill %s vs typical (median) %s" % (idx, cur, med))
    if not new:
        print("No knob change needed or found.")
    else:
        for at, v in new.items():
            print("Change %s: %s -> %s" % (names[at], tbl.rows[idx][at], v))
        print("Estimated bill after change: %.4g" % p)
    changes = {names[at]: v for at, v in new.items()}
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv)
