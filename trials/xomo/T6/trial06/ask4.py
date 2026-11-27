import sys, json
from ezr import Tbl, csv, Num


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    xs = [c for c in tbl.cols.x]
    ys = tbl.cols.y
    isnum = [isinstance(c, Num) for c in xs]
    xlo = [float("inf")] * len(xs)
    xhi = [-float("inf")] * len(xs)
    ylo = [float("inf")] * len(ys)
    yhi = [-float("inf")] * len(ys)
    hist = []  # (xvals, yvals)
    flagged = []
    K, MINH, CAP = 5, 12, 800

    def dist(a, b):
        d = 0.0
        for j in range(len(xs)):
            u, v = a[j], b[j]
            if u == "?" or v == "?":
                g = 1.0
            elif isnum[j]:
                rng = xhi[j] - xlo[j]
                g = abs(u - v) / rng if rng > 0 else 0.0
            else:
                g = 0.0 if u == v else 1.0
            d += g * g
        return d

    def d2h(yv):
        s = 0.0
        for j, v in enumerate(yv):
            rng = yhi[j] - ylo[j]
            n = (v - ylo[j]) / rng if rng > 0 else 0.0
            s += n * n
        return (s / len(yv)) ** 0.5

    for i, r in enumerate(rows):
        xv = [r[c.at] for c in xs]
        for j, v in enumerate(xv):
            if isnum[j] and v != "?":
                xlo[j] = min(xlo[j], v)
                xhi[j] = max(xhi[j], v)
        if len(hist) >= MINH:
            pool = hist[-CAP:]
            allscores = sorted(d2h(h[1]) for h in hist)
            thr = allscores[max(0, len(allscores) // 4 - 1)]
            near = sorted(((dist(xv, h[0]), k) for k, h in enumerate(pool)))[:K]
            num = den = 0.0
            for d, k in near:
                w = 1.0 / (d ** 0.5 + 1e-3)
                num += w * d2h(pool[k][1])
                den += w
            if num / den <= thr:
                flagged.append(i)
        yv = [r[c.at] for c in ys]
        if all(v != "?" for v in yv):
            for j, v in enumerate(yv):
                ylo[j] = min(ylo[j], v)
                yhi[j] = max(yhi[j], v)
            hist.append((xv, yv))
    print("Flagged %d of %d arriving plans as likely top-quarter: %s"
          % (len(flagged), len(rows), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
