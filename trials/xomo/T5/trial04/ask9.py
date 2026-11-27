import sys
from math import sqrt
from ezr import Tbl, csv, some, srand, the


def score_rows(t, k=5, cap=200):
    rows = t.rows
    ys = t.cols.y
    ny = [[y.norm(r[y.at]) for y in ys] for r in rows]
    idx = list(range(len(rows)))
    srand(the.seed)
    scores = []
    for i, r in enumerate(rows):
        pool = idx if len(idx) <= cap else some(idx, cap)
        pool = [j for j in pool if j != i]
        near = sorted(pool, key=lambda j: t.distx(r, rows[j]))[:k]
        if not near:
            scores.append(0)
            continue
        d = 0
        for c in range(len(ys)):
            mu = sum(ny[j][c] for j in near) / len(near)
            d += (ny[i][c] - mu) ** 2
        scores.append(sqrt(d / max(1, len(ys))))
    return scores


def main(argv):
    t = Tbl(csv(argv[1]))
    scores = score_rows(t)
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    top = order[:5]
    print("Rows whose goals disagree most with those of the plans most similar in their inputs:")
    for i in top:
        print("row %d  misfit %.3f" % (i, scores[i]))
    if len(argv) > 2:
        for a in argv[2:]:
            try:
                i = int(a)
                print("row %d  misfit %.3f" % (i, scores[i]))
            except (ValueError, IndexError):
                pass
    import json
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
