import sys, json
import ezr
from ezr import Tbl, csv, srand, shuffle, ranks, the


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def run_picker(header, data, truth, seed, budget=12):
    """Pick one row, looking at the goals of at most `budget` rows."""
    srand(seed)
    ycols = [j for j, n in enumerate(header) if n.endswith(("+", "-"))]
    hidden = []
    for r in data:
        h = list(r)
        for j in ycols:
            h[j] = "?"
        hidden.append(h)
    t = Tbl([header] + hidden)
    index = {id(r): k for k, r in enumerate(t.rows)}
    looked = set()

    def label(row):
        k = index[id(row)]
        looked.add(k)
        for y in t.cols.y:
            row[y.at] = y.add(data[k][y.at])
        return row

    t.label = label
    t.model = True
    old_budget = the.budget
    the.budget = budget
    try:
        lab = t.acquirer(budget)
    finally:
        the.budget = old_budget
    assert len(looked) <= budget
    return index[id(lab[0])], len(looked)


def main(path):
    header, data = load(path)
    truth = Tbl([header] + data)
    d = [truth.disty(r) for r in truth.rows]
    n = len(d)
    best = min(range(n), key=lambda k: d[k])

    runs = 20
    picks, rands = [], []
    first_pick, first_looked = None, 0
    for k in range(runs):
        p, looked = run_picker(header, data, truth, 1000 + k)
        if k == 0:
            first_pick, first_looked = p, looked
        picks.append(d[p])
        srand(5000 + k)
        idx = shuffle(list(range(n)))[:12]
        rands.append(min(d[i] for i in idx))
    bests = [d[best]] * runs

    res = ranks({"picker": picks, "random": rands, "best": bests})
    rk = res["ranks"]

    def avg(x): return sum(x) / len(x)
    print("rows: %d, goals: %s" % (n, [y.name for y in truth.cols.y]))
    print("distance to heaven (0 = best), mean over %d runs:" % runs)
    print("  picker (<=12 labels): %.4f" % avg(picks))
    print("  random 12 (best of): %.4f" % avg(rands))
    print("  true best row %d:    %.4f" % (best, d[best]))
    print("picker chose row %d after looking at %d rows; its goals: %s" % (
        first_pick, first_looked, [data[first_pick][y.at] for y in truth.cols.y]))
    print("true best row goals: %s" % [data[best][y.at] for y in truth.cols.y])
    print("ranks (0 = best):", rk)
    out = {"ranks": {"picker": rk["picker"], "random": rk["random"],
                     "best": rk["best"]},
           "pick": first_pick}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
