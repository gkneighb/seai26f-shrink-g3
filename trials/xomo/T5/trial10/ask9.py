import sys
from ezr import Tbl, csv, shuffle, srand, rand


def load(path):
    return Tbl(csv(path))


def strangeness(tbl, k=5, cap=400):
    rows = tbl.rows
    ys = tbl.cols.y
    n = len(rows)

    def yv(r):
        out = []
        for y in ys:
            v = r[y.at]
            out.append(None if v == "?" else y.norm(v))
        return out

    Y = [yv(r) for r in rows]
    srand(1)
    idx = list(range(n))
    scores = []
    for i, r in enumerate(rows):
        if n - 1 <= cap:
            pool = [j for j in idx if j != i]
        else:
            pool = [j for j in shuffle(idx)[:cap + 1] if j != i][:cap]
        ds = sorted((tbl.distx(r, rows[j]), j) for j in pool)[:k]
        tot, cnt = 0.0, 0
        for g in range(len(ys)):
            if Y[i][g] is None:
                continue
            nb = [Y[j][g] for _, j in ds if Y[j][g] is not None]
            if not nb:
                continue
            nb.sort()
            med = nb[len(nb) // 2]
            tot += abs(Y[i][g] - med)
            cnt += 1
        scores.append((tot / cnt if cnt else 0.0, i))
    return scores


def main():
    tbl = load(sys.argv[1])
    scores = strangeness(tbl)
    order = sorted(scores, key=lambda t: (-t[0], t[1]))
    print("Rows whose goals (effort, months, defects, risk) disagree most")
    print("with those of plans having similar inputs:")
    for s, i in order[:5]:
        print("row %d  strangeness %.3f" % (i, s))
    top = [i for _, i in order[:5]]
    print("RESULT " + '{"strange": [' + ", ".join(map(str, top)) + "]}")


if __name__ == "__main__":
    main()
