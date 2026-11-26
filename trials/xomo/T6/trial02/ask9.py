import sys, json
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def vec(t, r):
    out = []
    for c in t.cols.x:
        v = r[c.at]
        if isinstance(c, Num) and v != "?":
            out.append(c.norm(v))
        else:
            out.append(v)
    return out


def dist(t, a, b):
    tot = 0.0
    for c, x, y in zip(t.cols.x, a, b):
        if x == "?" and y == "?":
            d = 1.0
        elif isinstance(c, Num):
            if x == "?":
                d = 0.0 if y > 0.5 else 1.0
                d = abs(d - y)
            elif y == "?":
                d = 0.0 if x > 0.5 else 1.0
                d = abs(x - d)
            else:
                d = abs(x - y)
        else:
            d = 0.0 if x == y else 1.0
        tot += d * d
    return (tot / (len(a) or 1)) ** 0.5


def strangeness(t, cand, k=5):
    ys = t.cols.y
    known = [i for i, r in enumerate(t.rows)
             if all(r[y.at] != "?" for y in ys)]
    cand = [i for i in cand if i in set(known)]
    if len(known) < 2:
        return []
    vs = {i: vec(t, t.rows[i]) for i in known}
    sds = []
    for y in ys:
        vals = [t.rows[i][y.at] for i in known]
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
        sds.append(sd or 1.0)
    out = []
    for i in cand:
        near = sorted((dist(t, vs[i], vs[j]), j) for j in known if j != i)[:k]
        ws = [1.0 / (d + 1e-3) for d, _ in near]
        sw = sum(ws)
        tot = 0.0
        for n, y in enumerate(ys):
            p = sum(w * t.rows[j][y.at] for w, (_, j) in zip(ws, near)) / sw
            z = (t.rows[i][y.at] - p) / sds[n]
            tot += z * z
        out.append((-(tot / len(ys)) ** 0.5, i))
    out.sort()
    return [(-s, i) for s, i in out]


def main(argv):
    t = load(argv[1])
    if len(argv) > 2:
        cand = [int(a) for a in argv[2:] if 0 <= int(a) < len(t.rows)]
    else:
        cand = list(range(len(t.rows)))
    sc = strangeness(t, cand)
    top = sc[:5]
    print("Plans whose goals least fit what similar plans show "
          "(nearest-neighbour prediction error, in std units):")
    for s, i in top:
        r = t.rows[i]
        goals = ", ".join("%s=%s" % (y.name, r[y.at]) for y in t.cols.y)
        print("row %d  oddness=%.3f  %s" % (i, s, goals))
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
