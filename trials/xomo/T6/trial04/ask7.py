import sys, json
from ezr import Tbl, csv, rand, show

BUDGET = 12
START = 4
K = 3


def d2h_all(t, labs, ys):
    """Distance to heaven for labelled rows, normalised by labelled range only."""
    vals = {i: [t.rows[i][y.at] for y in ys] for i in labs}
    lo, hi = [], []
    for j in range(len(ys)):
        col = [v[j] for v in vals.values() if v[j] != "?"]
        lo.append(min(col) if col else 0)
        hi.append(max(col) if col else 1)
    out = {}
    for i, v in vals.items():
        s, n = 0.0, 0
        for j, y in enumerate(ys):
            if v[j] == "?":
                s += 1.0
            else:
                z = (v[j] - lo[j]) / (hi[j] - lo[j] + 1e-32)
                s += abs(z - y.heaven) ** 2
            n += 1
        out[i] = (s / max(n, 1)) ** 0.5
    return out


def run(path):
    t = Tbl(csv(path))
    n = len(t.rows)
    ys = t.cols.y
    budget = min(BUDGET, n)
    labs = []
    # farthest-first start from a random row
    first = rand(n) - 1
    labs.append(first)
    dmin = {i: t.distx(t.rows[i], t.rows[first]) for i in range(n)}
    while len(labs) < min(START, budget):
        nxt = max((i for i in range(n) if i not in labs), key=lambda i: dmin[i])
        labs.append(nxt)
        for i in range(n):
            d = t.distx(t.rows[i], t.rows[nxt])
            if d < dmin[i]:
                dmin[i] = d
    while len(labs) < budget:
        score = d2h_all(t, labs, ys)
        best = None
        for i in range(n):
            if i in score:
                continue
            near = sorted((t.distx(t.rows[i], t.rows[j]), j) for j in labs)[:K]
            ws = [1.0 / (d + 1e-6) for d, _ in near]
            pred = sum(w * score[j] for w, (_, j) in zip(ws, near)) / sum(ws)
            if best is None or pred < best[0]:
                best = (pred, i)
        if best is None:
            break
        labs.append(best[1])
    score = d2h_all(t, labs, ys)
    picks = sorted(labs, key=lambda i: (score[i], i))
    return labs, picks, score


def main(path):
    labs, picks, score = run(path)
    print("Send these %d plans for full cost review (best first, "
          "distance to heaven, 0 = ideal):" % len(picks))
    for i in picks:
        print("row %d  d2h=%s" % (i, show(score[i])))
    print("RESULT " + json.dumps({"labelled": labs, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
