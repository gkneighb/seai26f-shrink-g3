import sys, json
from ezr import Tbl, csv, srand, some, ranks, the, rand


def load(path):
    return Tbl(csv(path))


def yval(t, r):
    return r[t.cols.y[0].at]


def run(path, trials=20):
    t = load(path)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    ok = [r for r in t.rows if yval(t, r) != "?"]
    truebest = min(ok, key=lambda r: yval(t, r))
    pk, rd = [], []
    pick = None
    for k in range(trials):
        srand(the.seed + k)
        lab = t.acquirer(min(12, the.budget if False else 12))
        lab = [r for r in lab if yval(t, r) != "?"]
        b = min(lab, key=lambda r: yval(t, r))
        if k == 0:
            pick = idx[id(b)]
        pk.append(yval(t, b))
        rr = some(ok, 12)
        rd.append(min(yval(t, r) for r in rr))
    bs = [yval(t, truebest)] * trials
    res = ranks({"picker": pk, "random": rd, "best": bs})
    rk = res["ranks"]
    med = lambda v: sorted(v)[len(v) // 2]
    print("rows:", len(t.rows), "trials:", trials)
    print("median bill  picker=%s random=%s best=%s" %
          (med(pk), med(rd), med(bs)))
    print("picker's choice: row", pick, "bill", yval(t, t.rows[pick]))
    print("cheapest ever seen: row", idx[id(truebest)], "bill", yval(t, truebest))
    print("ranks (0 best):", rk)
    out = {"ranks": {"picker": rk["picker"], "random": rk["random"],
                     "best": rk["best"]}, "pick": pick}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    run(sys.argv[1])
