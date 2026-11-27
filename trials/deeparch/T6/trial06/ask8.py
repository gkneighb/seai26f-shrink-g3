import sys, json
from itertools import combinations, product
from ezr import Tbl, Tree, csv, Num


def cands(rows, c, cap):
    vals = sorted(set(r[c.at] for r in rows if r[c.at] != "?"),
                  key=lambda v: (str(type(v)), v))
    if len(vals) > cap:
        vals = [vals[i * (len(vals) - 1) // (cap - 1)] for i in range(cap)]
    return vals


def cost(c, a, b):
    if a == b:
        return 0.0
    if isinstance(c, Num):
        return abs(a - b) / (c.div() + 1e-32)
    return 1.0


def main(path, picks=None):
    t = Tbl(csv(path))
    y = t.cols.y[0]
    at = y.at
    rows = t.rows
    k = int(picks[0])
    row = rows[k]
    known = sorted(r[at] for r in rows if r[at] != "?")
    med = known[len(known) // 2]
    lab = [r for r in rows if r[at] != "?"]
    lt = t.clone(lab)
    tree = Tree(lt, lab, Y=lambda r: r[at])

    def pred(r):
        return tree.leaf(lt, r)

    cur = row[at]
    base = pred(row)
    print("Row %d bill %s; typical (median) bill %.4g; model predicts %.4g"
          % (k, cur, med, base))
    best = None  # (cost, changes)

    def consider(ch):
        nonlocal best
        r = list(row)
        for c, v in ch:
            r[c.at] = v
        if pred(r) < med:
            cs = sum(cost(c, row[c.at], v) for c, v in ch)
            if best is None or cs < best[0]:
                best = (cs, ch)

    xs = t.cols.x
    cv = {c.at: [v for v in cands(rows, c, 30) if v != row[c.at]] for c in xs}
    if not (cur != "?" and cur <= med) and base >= med or cur == "?":
        pass
    for size in (1, 2):
        if best:
            break
        for cols in combinations(xs, size):
            for vs in product(*[cv[c.at] for c in cols]):
                consider(list(zip(cols, vs)))
    if not best:
        # greedy fallback
        r = list(row)
        ch = []
        used = set()
        for _ in range(len(xs)):
            opt = None
            for c in xs:
                if c.at in used:
                    continue
                for v in cv[c.at]:
                    z = list(r)
                    z[c.at] = v
                    p = pred(z)
                    sc = (p, cost(c, row[c.at], v))
                    if opt is None or sc < opt[0]:
                        opt = (sc, c, v)
            if not opt:
                break
            _, c, v = opt
            r[c.at] = v
            used.add(c.at)
            ch.append((c, v))
            if pred(r) < med:
                break
        best = (0, ch)
    changes = {c.name: v for c, v in best[1]}
    if base < med and cur != "?" and cur < med:
        changes = {}
    if changes:
        print("Smallest knob change predicted to get under typical bill:")
        for c, v in best[1]:
            print("  %s: %s -> %s" % (c.name, row[c.at], v))
    else:
        print("No change needed; already under the typical bill.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
