import sys, json, itertools
from ezr import Tbl, Tree, csv, TINY


def predict(trees, tbl, row):
    return [t.leaf(tbl, row) for t in trees]


def ok(p):
    return all(m < 0.5 for m in p)


def used(t, acc):
    if t.at is not None:
        acc.add(t.at)
        used(t.yes, acc)
        used(t.no, acc)


def cand_values(tbl, at, k=30):
    vs = sorted({r[at] for r in tbl.rows if r[at] != "?"})
    if len(vs) > k:
        vs = [vs[int(i * (len(vs) - 1) / (k - 1))] for i in range(k)]
    return vs


def main(file, n):
    tbl = Tbl(csv(file))
    cols = tbl.cols
    row = tbl.rows[n]
    goals = [c.at for c in cols.y]
    trees = []
    for g in goals:
        trees.append(Tree(tbl, tbl.rows, Y=(lambda gg: lambda r: r[gg])(g)))
    base = predict(trees, tbl, row)
    print("row", n, "goals", [row[g] for g in goals], "model", [round(b, 2) for b in base])
    ats = set()
    for t in trees:
        used(t, ats)
    ats = sorted(a for a in ats if a not in goals)
    cv = {a: cand_values(tbl, a) for a in ats}
    sd = {a: cols.all[a].div() + TINY for a in ats}
    best = None
    for k in (1, 2, 3):
        if k == 3 and len(ats) > 12:
            break
        found = None
        for combo in itertools.combinations(ats, k):
            for vals in itertools.product(*[cv[a] for a in combo]):
                if any(v == row[a] for a, v in zip(combo, vals)):
                    continue
                r2 = list(row)
                for a, v in zip(combo, vals):
                    r2[a] = v
                if ok(predict(trees, tbl, r2)):
                    cost = sum(abs(v - row[a]) / sd[a] for a, v in zip(combo, vals))
                    if found is None or cost < found[0]:
                        found = (cost, dict(zip(combo, vals)))
        if found:
            best = found[1]
            break
    changes = {}
    if best:
        for a, v in best.items():
            changes[cols.all[a].name] = v
    else:
        # fallback: nearest row the model/data says is unflagged
        cands = [r for r in tbl.rows if all(r[g] == 0 for g in goals)]
        if cands:
            r = min(cands, key=lambda z: tbl.distx(row, z))
            for c in cols.x:
                if r[c.at] != row[c.at]:
                    changes[c.name] = r[c.at]
    print("Recommended minimal change:")
    for k, v in changes.items():
        orig = row[[c.name for c in cols.all].index(k)]
        print("  %s: %s -> %s" % (k, orig, v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
