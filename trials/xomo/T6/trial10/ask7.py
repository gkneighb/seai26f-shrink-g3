import sys, json
from ezr import Tbl, csv

BUDGET = 12


def main(path, rows_wanted=None):
    src = list(csv(path))
    header, truth = src[0], src[1:]
    probe = Tbl([header])
    yat = [y.at for y in probe.cols.y]
    # hide goals: the table never sees them
    hidden = [[("?" if j in yat else v) for j, v in enumerate(r)] for r in truth]
    tbl = Tbl([header] + hidden)
    rows = tbl.rows
    n = len(rows)
    labelled = {}

    def label(i):
        if i in labelled or len(labelled) >= BUDGET:
            return
        labelled[i] = [truth[i][a] for a in yat]

    cache = {}

    def dist(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in cache:
            cache[k] = tbl.distx(rows[i], rows[j])
        return cache[k]

    def scores():
        ids = list(labelled)
        vals = [labelled[i] for i in ids]
        nc = len(yat)
        lo = [min((v[c] for v in vals if isinstance(v[c], (int, float))), default=0) for c in range(nc)]
        hi = [max((v[c] for v in vals if isinstance(v[c], (int, float))), default=1) for c in range(nc)]
        out = {}
        for i, v in zip(ids, vals):
            s = 0
            for c in range(nc):
                x = v[c]
                if not isinstance(x, (int, float)):
                    z = 1
                else:
                    z = (x - lo[c]) / (hi[c] - lo[c] + 1e-9)
                s += z * z
            out[i] = (s / nc) ** 0.5
        return out

    if n == 0:
        print("No plans.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    # seed: farthest-point spread
    seeds = [0]
    mind = [dist(0, j) for j in range(n)]
    while len(seeds) < min(5, n):
        j = max(range(n), key=lambda t: (mind[t], -t))
        seeds.append(j)
        for t in range(n):
            mind[t] = min(mind[t], dist(j, t))
    for s in seeds:
        label(s)

    # exploit: label the row predicted best from nearest labelled neighbours
    while len(labelled) < min(BUDGET, n):
        sc = scores()
        best = None
        for i in range(n):
            if i in labelled:
                continue
            near = sorted((dist(i, j), j) for j in sc)[:3]
            ws = [1.0 / (d + 1e-3) for d, _ in near]
            p = sum(w * sc[j] for w, (_, j) in zip(ws, near)) / sum(ws)
            if best is None or p < best[0]:
                best = (p, i)
        label(best[1])

    sc = scores()
    picks = sorted(labelled, key=lambda i: (sc[i], i))
    print("Send these %d plans for review, best first (row numbers from 0):" % len(picks))
    for i in picks:
        print("row %d  d2h=%.4f" % (i, sc[i]))
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
