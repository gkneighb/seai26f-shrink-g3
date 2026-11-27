import sys, json
from ezr import csv, Tbl, some
from ask7 import load


def main(path):
    header, raw, hidden, ys = load(path)
    th = Tbl([header] + hidden)
    tr = Tbl([header] + raw)
    names = header
    idx = [names.index(n) for n in
           ("ATFD_method", "LOC_method", "CYCLO_method", "FDP_method",
            "MAXNESTING_method", "CC_method", "NOLV_method",
            "FANOUT_method", "CFNAMM_method") if n in names]
    wts = {"ATFD_method": 2, "FDP_method": 2, "LOC_method": 1.5,
           "CYCLO_method": 1.5}

    def score(r):
        s = 0.0
        for j in idx:
            v = r[j]
            if v == "?":
                continue
            n = th.cols.all[j].norm(v)
            if n != "?":
                s += n * wts.get(names[j], 1)
        return s

    n = len(raw)
    known = [i for i in range(n) if all(raw[i][a] != "?" for a in ys)]
    if not known:
        print("no labelled rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    kset = set(known)
    d = {i: tr.disty(tr.rows[i]) for i in known}

    ranked = sorted(range(n), key=lambda i: (-score(th.rows[i]), i))
    cand = ranked[:12]
    lab = [i for i in cand if i in kset]
    pool = lab or cand[:1]
    pick = min(pool, key=lambda i: (d.get(i, 9), i))

    rnd = some(known, 12)
    rpick = min(rnd, key=lambda i: (d[i], i))
    best = min(known, key=lambda i: (d[i], i))

    vals = list(d.values())
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
    thr = 0.35 * sd

    items = sorted([("picker", d.get(pick, 9)), ("random", d[rpick]),
                    ("best", d[best])], key=lambda z: z[1])
    ranks = {}
    rank, start = 0, items[0][1]
    for k, v in items:
        if v - start > thr:
            rank += 1
            start = v
        ranks[k] = rank

    print("Distance to heaven (lower = smellier); tie threshold %.3f" % thr)
    print("picker (12 reviewed): row %d d2h %.3f" % (pick, d.get(pick, float('nan'))))
    print("random 12 best: row %d d2h %.3f" % (rpick, d[rpick]))
    print("true best: row %d d2h %.3f" % (best, d[best]))
    print("ranks (0 best):", ranks)
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1])
