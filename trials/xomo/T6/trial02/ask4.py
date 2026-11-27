import sys, json
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def stream(t, k=5, warm=10, quart=0.25, need=0.5):
    xs = t.cols.x
    ys = t.cols.y
    lo = {c.at: float("inf") for c in xs}
    hi = {c.at: -float("inf") for c in xs}
    glo = [float("inf")] * len(ys)
    ghi = [-float("inf")] * len(ys)
    seen = []          # rows with known goals
    flagged = []
    for i, r in enumerate(t.rows):
        # decide before seeing goals
        if len(seen) >= warm:
            ds = d2h_all(ys, seen, glo, ghi)
            srt = sorted(ds)
            q = srt[max(0, int(quart * len(srt)) - 1)]
            near = []
            for j, s in enumerate(seen):
                near.append((dist(xs, r, s, lo, hi), j))
            near.sort()
            top = near[:k]
            good = sum(1 for _, j in top if ds[j] <= q)
            if good / len(top) >= need:
                flagged.append(i)
        # now the row arrives fully: learn from it
        for c in xs:
            v = r[c.at]
            if isinstance(c, Num) and v != "?":
                lo[c.at] = min(lo[c.at], v)
                hi[c.at] = max(hi[c.at], v)
        if all(r[y.at] != "?" for y in ys):
            for n, y in enumerate(ys):
                glo[n] = min(glo[n], r[y.at])
                ghi[n] = max(ghi[n], r[y.at])
            seen.append(r)
    return flagged


def d2h_all(ys, seen, glo, ghi):
    out = []
    for r in seen:
        s = 0.0
        for n, y in enumerate(ys):
            span = ghi[n] - glo[n]
            v = (r[y.at] - glo[n]) / span if span > 0 else 0.5
            s += (v - y.heaven) ** 2
        out.append((s / len(ys)) ** 0.5)
    return out


def dist(xs, a, b, lo, hi):
    tot = 0.0
    for c in xs:
        x, y = a[c.at], b[c.at]
        if x == "?" or y == "?":
            d = 1.0
        elif isinstance(c, Num):
            span = hi[c.at] - lo[c.at]
            if span > 0:
                d = abs(x - y) / span
                d = min(d, 1.0)
            else:
                d = 0.0
        else:
            d = 0.0 if x == y else 1.0
        tot += d * d
    return tot


def main(argv):
    t = load(argv[1])
    flagged = stream(t)
    print("Rows judged likely to be among the best quarter when they arrived:")
    print("Flagged %d of %d plans: %s" % (len(flagged), len(t.rows), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv)
