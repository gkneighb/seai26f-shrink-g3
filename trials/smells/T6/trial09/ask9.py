import sys, json
from ezr import Tbl, csv, Num, the


def load(path):
    return Tbl(csv(path))


def select(argv, n):
    sel = []
    for a in argv[2:]:
        for p in a.replace(",", " ").split():
            try:
                k = int(p)
            except ValueError:
                continue
            if 0 <= k < n:
                sel.append(k)
    return sel or list(range(n))


def encode(t, row):
    out = []
    for c in t.cols.x:
        v = row[c.at]
        if v == "?":
            out.append(None)
        elif isinstance(c, Num) and not isinstance(v, str):
            out.append(c.norm(v))
        else:
            out.append(v)
    return out


def dist(a, b, isnum):
    d = 0.0
    for x, y, nm in zip(a, b, isnum):
        if x is None or y is None:
            g = 1.0
        elif nm:
            g = abs(x - y)
        else:
            g = 0.0 if x == y else 1.0
        d += g * g
    return (d / max(1, len(a))) ** 0.5


def strangeness(t, idx, sample=100):
    enc = {k: encode(t, t.rows[k]) for k in idx}
    isnum = [isinstance(c, Num) for c in t.cols.x]
    step = max(1, len(idx) // sample)
    ref = idx[::step][:sample]
    out = {}
    for k in idx:
        tot, n = 0.0, 0
        for j in ref:
            if j == k:
                continue
            tot += dist(enc[k], enc[j], isnum)
            n += 1
        out[k] = tot / n if n else 0.0
    return out


def main(argv):
    t = load(argv[1])
    idx = select(argv, len(t.rows))
    s = strangeness(t, idx)
    ranked = sorted(idx, key=lambda k: (-s[k], k))
    top = ranked[:5]
    names = t.cols.names
    li = names.index("LOC_method") if "LOC_method" in names else None
    print("Strangest methods (most unlike the rest of the codebase, by "
          "code metrics only):")
    for k in top:
        extra = ""
        if li is not None:
            extra = ", LOC=%s" % t.rows[k][li]
        print("row %d: mean distance to others %.3f%s" % (k, s[k], extra))
    print("These are outliers; check whether they are generated code.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
