import sys, json
from ezr import Tbl, csv


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def analyse(path, frac=0.25):
    tbl = Tbl(csv(path))
    ys = [c.at for c in tbl.cols.y]
    rows = [r for r in tbl.rows if all(isnum(r[a]) for a in ys)]
    ds = sorted((tbl.disty(r), i) for i, r in enumerate(rows))
    nbad = max(1, int(len(ds) * frac))
    badidx = {i for _, i in ds[-nbad:]}
    bad = [rows[i] for i in badidx]
    good = [r for i, r in enumerate(rows) if i not in badidx]
    found = []
    for c in tbl.cols.x:
        at = c.at
        vals = sorted({r[at] for r in rows if r[at] != "?"})
        if not vals:
            continue
        numeric = all(isnum(v) for v in vals)
        if numeric:
            if len(vals) > 20:
                cand = [vals[int(k * (len(vals) - 1) / 19)] for k in range(20)]
                cand = sorted(set(cand))
            else:
                cand = vals
            options = [(a, b) for i, a in enumerate(cand) for b in cand[i:]]
        else:
            options = [(v, v) for v in vals]
        best = None
        for a, b in options:
            def inn(r):
                x = r[at]
                if x == "?":
                    return False
                return (a <= x <= b) if numeric else x == a
            sb = sum(1 for r in bad if inn(r)) / max(1, len(bad))
            sg = sum(1 for r in good if inn(r)) / max(1, len(good))
            s = sb - sg
            if best is None or s > best[0]:
                best = (s, a, b, sb, sg)
        if best and best[0] > 0:
            found.append((best[0], c.name, best[1], best[2], best[3], best[4], numeric))
    found.sort(key=lambda t: -t[0])
    return found[:6], len(rows), nbad


def main(path, picks=None):
    found, n, nbad = analyse(path)
    print("Worst %d of %d plans (by distance to heaven over all goals) compared with the rest." % (nbad, n))
    print("Factors most over-represented among bad plans:")
    factors = []
    for s, name, a, b, sb, sg, numeric in found:
        if a == b:
            factors.append({"column": name, "value": a})
            desc = "%s = %s" % (name, a)
        else:
            factors.append({"column": name, "lo": a, "hi": b})
            desc = "%s in %s..%s" % (name, a, b)
        print("  %s: in %.0f%% of bad plans vs %.0f%% of others" % (desc, sb * 100, sg * 100))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
