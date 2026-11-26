import sys, json
from ezr import Tbl, csv, shuffle, srand, the

BUDGET = 12
K = 3


def main(path, picks=None):
    srand(the.seed)
    tbl = Tbl(csv(path))
    rows = tbl.rows
    n = len(rows)
    ys = tbl.cols.y
    labelled = []
    dist = {}  # labelled index -> list of distances to all rows

    def look(i):
        labelled.append(i)
        dist[i] = [tbl.distx(rows[i], r) for r in rows]

    def scores():
        # normalise using only the goals we have paid to see
        lo, hi = {}, {}
        for y in ys:
            vs = [rows[i][y.at] for i in labelled if rows[i][y.at] != "?"]
            lo[y.at] = min(vs) if vs else 0
            hi[y.at] = max(vs) if vs else 1
        out = {}
        for i in labelled:
            ds = []
            for y in ys:
                v = rows[i][y.at]
                if v == "?":
                    continue
                rng = hi[y.at] - lo[y.at]
                nv = (v - lo[y.at]) / rng if rng > 0 else 0.0
                ds.append((nv - y.heaven) ** 2)
            if ds:
                out[i] = (sum(ds) / len(ds)) ** 0.5
        return out

    def predict(sc, j):
        near = sorted((dist[i][j], i) for i in sc)[:K]
        num = den = 0.0
        for d, i in near:
            w = 1.0 / (d + 1e-3)
            num += w * sc[i]
            den += w
        return num / den if den else 1.0

    order = shuffle(list(range(n)))
    if n == 0:
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    look(order[0])
    # farthest-point seeding for diversity
    while len(labelled) < min(4, n):
        lab = set(labelled)
        cand = [j for j in order if j not in lab]
        if not cand:
            break
        j = max(cand, key=lambda j: min(dist[i][j] for i in labelled))
        look(j)
    step = 0
    while len(labelled) < min(BUDGET, n):
        lab = set(labelled)
        cand = [j for j in range(n) if j not in lab]
        if not cand:
            break
        sc = scores()
        if not sc:
            j = cand[0]
        elif step % 3 == 2:
            j = max(cand, key=lambda j: min(dist[i][j] for i in labelled))
        else:
            j = min(cand, key=lambda j: (predict(sc, j), j))
        look(j)
        step += 1

    sc = scores()
    lab = set(labelled)
    final = {}
    for j in range(n):
        if j in sc:
            final[j] = sc[j]
        elif j not in lab and sc:
            final[j] = predict(sc, j)
    ranked = sorted(final, key=lambda j: (final[j], j))
    top = ranked[:BUDGET]
    print("Looked at goals of %d plans: %s" % (len(labelled), labelled))
    print("Recommended %d plans for full review, best first: %s" % (len(top), top))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": top}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
