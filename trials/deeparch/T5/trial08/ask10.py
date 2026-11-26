import sys
from ezr import csv, Tbl, srand, rand, ranks, some

def load(path):
    data = list(csv(path))
    return data[0], data[1:]

def picker_run(header, rows, ys, seed):
    srand(seed)
    hidden = [r[:-1] + ["?"] for r in rows]
    lookup = {tuple(r[:-1]): r[-1] for r in rows}
    calls = [0]
    def model(x, n):
        calls[0] += 1
        return [lookup[tuple(x)]]
    t = Tbl([header] + hidden)
    t.model = model
    ident = {id(r): i for i, r in enumerate(hidden)}
    lab = t.acquirer(12)
    assert calls[0] <= 12
    pick = ident[id(lab[0])]
    return pick, ys[pick], calls[0]

def random_run(rows, ys, seed):
    srand(seed)
    idx = some(list(range(len(rows))), 12)
    return min(ys[i] for i in idx)

def main(path):
    header, rows = load(path)
    ys = [r[-1] for r in rows]
    trials = 20
    pickv, randv = [], []
    first = None
    used = 0
    for s in range(trials):
        p, v, c = picker_run(header, rows, ys, 1000 + s)
        if first is None:
            first, used = p, c
        pickv.append(v)
        randv.append(random_run(rows, ys, 5000 + s))
    best = min(ys)
    bi = ys.index(best)
    res = ranks({"picker": pickv, "random": randv, "best": [best] * trials})
    r = res["ranks"]
    print("rows: %d, labels used by picker: %d" % (len(rows), used))
    print("best bill (cheapest ever seen): %s at row %d" % (best, bi))
    print("picker chose row %d with bill %s" % (first, ys[first]))
    print("median over %d trials: picker %s, random-12 %s" % (
        trials, sorted(pickv)[trials // 2], sorted(randv)[trials // 2]))
    print("ranks (0 best):", r)
    import json
    print("RESULT " + json.dumps({"ranks": {"picker": r["picker"],
          "random": r["random"], "best": r["best"]}, "pick": first}))

if __name__ == "__main__":
    main(sys.argv[1])
