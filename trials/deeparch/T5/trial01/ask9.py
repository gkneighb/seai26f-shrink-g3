import sys
from ezr import csv, Tbl


def load(path):
    return Tbl(csv(path))


def vectors(t):
    out = []
    for r in t.rows:
        out.append([c.norm(r[c.at]) if r[c.at] != "?" else 0.5 for c in t.cols.x])
    return out


def scores(t, k=10):
    y = t.cols.y[0]
    ys = [r[y.at] for r in t.rows]
    vs = vectors(t)
    n = len(vs)
    known = [v for v in ys if v != "?"]
    sk = sorted(known)
    med = sk[len(sk) // 2]
    devs = sorted(abs(v - med) for v in known)
    gscale = devs[len(devs) // 2] or 1e-9
    out = []
    for i in range(n):
        if ys[i] == "?":
            out.append(0.0)
            continue
        vi = vs[i]
        ds = []
        for j in range(n):
            if j == i or ys[j] == "?":
                continue
            vj = vs[j]
            d = 0.0
            for a, b in zip(vi, vj):
                d += (a - b) ** 2
            ds.append((d, ys[j]))
        ds.sort(key=lambda p: p[0])
        nb = sorted(p[1] for p in ds[:k])
        m = nb[len(nb) // 2]
        mad = sorted(abs(v - m) for v in nb)[len(nb) // 2]
        out.append(abs(ys[i] - m) / (mad + gscale))
    return out


def main():
    t = load(sys.argv[1])
    s = scores(t)
    order = sorted(range(len(s)), key=lambda i: -s[i])
    top = order[:5]
    print("Strangest runs (bill does not fit settings):")
    for i in top:
        print(i, "score=%.3f" % s[i], "bill=", t.rows[i][t.cols.y[0].at])
    for a in sys.argv[2:]:
        try:
            i = int(a)
            print("row", i, "score=%.3f" % s[i])
        except (ValueError, IndexError):
            pass
    import json
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
