import sys, json
from ezr import csv, Tbl, srand, some, ranks, the, show


def load(path):
    return Tbl(csv(path))


def pick(t, idx):
    lab = t.acquirer(the.budget)
    lab = lab[:the.budget]
    return lab[0]


def main(path, extra):
    t = load(path)
    idx = {id(r): i for i, r in enumerate(t.rows)}
    Y = t.Y()
    d2h = {id(r): Y(r) for r in t.rows}
    bestrow = min(t.rows, key=lambda r: d2h[id(r)])
    bestv = d2h[id(bestrow)]

    srand(the.seed)
    first = pick(t, idx)
    pick_row = idx[id(first)]

    reps = 20
    res = {"picker": [], "random": [], "best": []}
    for k in range(reps):
        srand(the.seed + k + 1)
        p = pick(t, idx)
        res["picker"].append(d2h[id(p)])
        rs = some(t.rows, the.budget)
        res["random"].append(min(d2h[id(r)] for r in rs))
        res["best"].append(bestv)

    out = ranks(res)["ranks"]

    print("rows:", len(t.rows), " labels used by picker: at most", the.budget)
    print("distance to heaven (lower is better), median over %d runs:" % reps)
    for k, v in res.items():
        s = sorted(v)
        print("  %-7s median %s  rank %d" % (k, show(s[len(s)//2]), out[k]))
    print("picker's choice: row", pick_row, "d2h", show(d2h[id(first)]),
          "goals", show([first[c.at] for c in t.cols.y]))
    print("true best: row", idx[id(bestrow)], "d2h", show(bestv),
          "goals", show([bestrow[c.at] for c in t.cols.y]))
    for a in extra:
        try:
            n = int(a)
            r = t.rows[n]
            print("row", n, "d2h", show(d2h[id(r)]))
        except (ValueError, IndexError):
            pass

    print("RESULT " + json.dumps({
        "ranks": {"picker": out["picker"], "random": out["random"],
                  "best": out["best"]},
        "pick": pick_row}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
