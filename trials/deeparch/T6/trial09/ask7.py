import sys, json
from ezr import Tbl, csv, rand, srand

BUDGET = 12


def pick_rows(t):
    y = t.cols.y[0].at
    n = len(t.rows)
    cand = [i for i in range(n) if t.rows[i][y] != "?"]
    if not cand:
        return [], []
    srand(1234567891)
    cache = {}

    def d(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in cache:
            cache[k] = t.distx(t.rows[i], t.rows[j])
        return cache[k]

    lab = []
    yv = {}

    def look(i):
        lab.append(i)
        yv[i] = t.rows[i][y]

    # seed: random start, then farthest-first for diversity
    look(cand[rand(len(cand)) - 1])
    while len(lab) < 4 and len(lab) < len(cand):
        best, bd = None, -1
        for i in cand:
            if i in yv:
                continue
            m = min(d(i, j) for j in lab)
            if m > bd:
                best, bd = i, m
        look(best)

    ys = sorted(yv.values())
    while len(lab) < min(BUDGET, len(cand)):
        allv = list(yv.values())
        spread = (max(allv) - min(allv)) or 1.0
        best, bs = None, None
        for i in cand:
            if i in yv:
                continue
            ds = sorted((d(i, j), yv[j]) for j in lab)[:3]
            w = [1.0 / (a + 1e-3) for a, _ in ds]
            pred = sum(wi * b for wi, (_, b) in zip(w, ds)) / sum(w)
            score = pred - 0.3 * spread * ds[0][0]
            if bs is None or score < bs:
                best, bs = i, score
        look(best)

    picks = sorted(lab, key=lambda i: yv[i])
    return lab, picks


def main(path, picks=None):
    t = Tbl(csv(path))
    lab, picks = pick_rows(t)
    y = t.cols.y[0].at
    print("Twelve configs to train (cheapest expected first):")
    for i in picks:
        print("row", i, "bill", t.rows[i][y])
    print("RESULT " + json.dumps({"labelled": lab, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
