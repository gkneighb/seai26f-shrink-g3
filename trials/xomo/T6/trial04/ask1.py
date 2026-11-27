import sys
from ezr import Tbl, csv, show


def score_rows(t):
    ys = t.cols.y
    out = []
    for i, r in enumerate(t.rows):
        if any(r[y.at] == "?" for y in ys):
            out.append((float("inf"), i))
        else:
            out.append((t.disty(r), i))
    return out


def main(path, picks=None):
    t = Tbl(csv(path))
    scored = score_rows(t)
    ranked = sorted(scored)
    names = [y.name for y in t.cols.y]
    print("Best plans by distance to heaven (0 = ideal) over", ", ".join(names))
    for d, i in ranked[:5]:
        r = t.rows[i]
        print("row %d  d2h=%s  %s" % (
            i, show(d), " ".join("%s=%s" % (y.name, show(r[y.at])) for y in t.cols.y)))
    if picks:
        d = dict((i, s) for s, i in scored)
        for p in picks:
            if 0 <= p < len(t.rows):
                print("requested row %d  d2h=%s" % (p, show(d[p])))
    best = [i for _, i in ranked[:5]]
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    args = sys.argv[1:]
    picks = [int(a) for a in args[1:]] if len(args) > 1 else None
    main(args[0], picks)
