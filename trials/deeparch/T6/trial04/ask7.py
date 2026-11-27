import sys, json
from ezr import csv, Tbl, srand, shuffle

BUDGET = 12


def run(path, only=None):
    data = list(csv(path))
    header, raw = data[0], data[1:]
    ycol = [i for i, n in enumerate(header) if n.endswith(("+", "-"))][0]
    truth = {i: r[ycol] for i, r in enumerate(raw)}   # hidden until revealed
    rows = []
    for r in raw:
        r = list(r)
        r[ycol] = "?"                                  # goals stay hidden
        rows.append(r)
    tbl = Tbl([header] + rows)
    n = len(rows)
    pool = list(range(n)) if only is None else [i for i in only if 0 <= i < n]
    srand(1234567891)
    labelled, vals = [], {}

    def reveal(i):
        assert len(labelled) < BUDGET
        labelled.append(i)
        vals[i] = truth[i]

    order = shuffle(pool)
    for i in order[:4]:
        reveal(i)
    while len(labelled) < min(BUDGET, len(pool)):
        best = None
        for i in pool:
            if i in vals:
                continue
            ds = sorted((tbl.distx(rows[i], rows[j]), j) for j in labelled)[:3]
            ws = [1.0 / (d + 1e-3) for d, _ in ds]
            pred = sum(w * vals[j] for w, (_, j) in zip(ws, ds)) / sum(ws)
            if best is None or pred < best[0]:
                best = (pred, i)
        reveal(best[1])
    picks = sorted(labelled, key=lambda i: (vals[i], i))
    return header[ycol], labelled, picks, vals


def main(argv):
    only = [int(a) for a in argv[2:]] if len(argv) > 2 else None
    name, labelled, picks, vals = run(argv[1], only)
    print("Twelve runs to launch (looked at goals of %d rows), best first:" % len(labelled))
    for i in picks:
        print("row %d: %s=%s" % (i, name, vals[i]))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv)
