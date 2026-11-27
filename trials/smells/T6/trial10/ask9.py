import sys, json
from ezr import Tbl, csv, Num, srand, some


def vectors(t):
    nums = [c for c in t.cols.x if isinstance(c, Num)]
    syms = [c for c in t.cols.x if not isinstance(c, Num)]
    out = []
    for r in t.rows:
        nv = []
        for c in nums:
            v = r[c.at]
            if v == "?" or isinstance(v, str):
                nv.append(0.5)
            else:
                nv.append(c.norm(float(v)))
        sv = tuple(r[c.at] for c in syms)
        out.append((nv, sv))
    return out


def strange(t, k=5, ref=150):
    vs = vectors(t)
    n = len(vs)
    srand(1234567891)
    idx = list(range(n))
    sample = sorted(some(idx, ref)) if n > ref else idx
    scores = []
    for i, (nv, sv) in enumerate(vs):
        ds = []
        for j in sample:
            if j == i:
                continue
            nw, sw = vs[j]
            d = sum(abs(a - b) for a, b in zip(nv, nw))
            d += sum(1 for a, b in zip(sv, sw) if a != b)
            ds.append(d)
        ds.sort()
        top = ds[:k]
        scores.append(sum(top) / len(top) if top else 0.0)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    return order[:5], scores


def main():
    t = Tbl(csv(sys.argv[1]))
    top, scores = strange(t)
    names = t.cols.names
    print("Methods least like the rest (by distance on code metrics only,")
    print("goal columns ignored). Possibly generated or unusual code:")
    for i in top:
        r = t.rows[i]
        info = {n: r[j] for j, n in enumerate(names)
                if n in ("LOC_method", "CYCLO_method", "NOP_method",
                         "ATFD_method", "MAXNESTING_method")}
        print(" row %d: strangeness %.3f %s" % (i, scores[i], info))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
