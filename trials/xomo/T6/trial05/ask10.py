import sys, json, random
from ezr import Tbl, srand, the, ranks
from ask6 import build, d2h, isnum


def picker(t0, seed):
    head = t0.cols.names
    ycols = [y.at for y in t0.cols.y]
    truth = [[r[j] for j in ycols] for r in t0.rows]
    body = []
    for r in t0.rows:
        q = list(r)
        for j in ycols:
            q[j] = "?"
        body.append(q)
    t = Tbl([head] + body)
    ident = {id(r): i for i, r in enumerate(t.rows)}
    looked = []

    def label(row):
        i = ident[id(row)]
        if i not in looked:
            looked.append(i)
        assert len(looked) <= 12
        for k, y in enumerate(t.cols.y):
            row[y.at] = y.add(truth[i][k])
        return row

    t.label = label
    t.model = True
    srand(seed)
    lab = t.acquirer(12)
    return ident[id(lab[0])], looked


def main(path):
    t0 = build(path)
    n = len(t0.rows)
    ds = [d2h(t0, r) for r in t0.rows]
    bestd = min(ds)
    bestrow = ds.index(bestd)
    trials = 20
    pk, rd = [], []
    pick = None
    for s in range(trials):
        p, looked = picker(t0, the.seed + s)
        if s == 0:
            pick = p
        pk.append(ds[p])
        rng = random.Random(1000 + s)
        idx = rng.sample(range(n), min(12, n))
        rd.append(min(ds[i] for i in idx))
    res = ranks({"picker": pk, "random": rd, "best": [bestd] * trials})
    rk = res["ranks"]
    med = lambda v: sorted(v)[len(v) // 2]
    print("Distance to heaven (lower is better), over %d repeats:" % trials)
    print("  picker (12 labels): median %.4f, chosen row %d (d2h %.4f)" % (med(pk), pick, ds[pick]))
    print("  random 12 (best of them): median %.4f" % med(rd))
    print("  best plan in set: row %d, %.4f" % (bestrow, bestd))
    print("Ranks (0 best, ties share):", rk)
    print("RESULT " + json.dumps({"ranks": {"picker": rk["picker"], "random": rk["random"],
                                            "best": rk["best"]}, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
