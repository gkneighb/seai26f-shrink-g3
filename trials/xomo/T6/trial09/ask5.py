import sys, json
from ezr import Tbl, csv, Num, Sym


def known(t, row):
    return all(row[c.at] != "?" for c in t.cols.y)


def cand_points(vals, k=12):
    d = sorted(set(vals))
    if len(d) <= k:
        return d
    return sorted({d[int(i * (len(d) - 1) / (k - 1))] for i in range(k)})


def best_for(c, rows, bad):
    pairs = [(r[c.at], b) for r, b in zip(rows, bad) if r[c.at] != "?"]
    nb = sum(1 for _, b in pairs if b)
    ng = len(pairs) - nb
    if nb == 0 or ng == 0:
        return None
    best = None

    def consider(inside, spec):
        nonlocal best
        n_in = len(inside)
        if n_in < 3:
            return
        bi = sum(1 for b in inside if b)
        gi = n_in - bi
        score = bi / nb - gi / ng
        if best is None or score > best[0]:
            best = (score, spec, bi / n_in)

    if isinstance(c, Sym):
        for v in set(p[0] for p in pairs):
            consider([b for x, b in pairs if x == v],
                     {"column": c.name, "value": v})
    else:
        pts = cand_points([p[0] for p in pairs])
        for i, a in enumerate(pts):
            for z in pts[i:]:
                if a == pts[0] and z == pts[-1]:
                    continue
                inside = [b for x, b in pairs if a <= x <= z]
                spec = ({"column": c.name, "value": a} if a == z
                        else {"column": c.name, "lo": a, "hi": z})
                consider(inside, spec)
    return best


def main(path, args):
    t = Tbl(csv(path))
    rows = [r for r in t.rows if known(t, r)]
    ys = [t.disty(r) for r in rows]
    srt = sorted(ys)
    thr = srt[int(0.75 * (len(srt) - 1))]
    bad = [y > thr for y in ys]
    found = []
    for c in t.cols.x:
        b = best_for(c, rows, bad)
        if b and b[0] > 0.1:
            found.append(b)
    found.sort(key=lambda z: -z[0])
    found = found[:6]
    print("Worst quarter of plans (by distance to heaven over effort, months, "
          "defects, risks) are most marked by:")
    for s, spec, p in found:
        if "value" in spec:
            d = "%s = %s" % (spec["column"], spec["value"])
        else:
            d = "%s in %s..%s" % (spec["column"], spec["lo"], spec["hi"])
        print("  %s  (separation %.2f, %.0f%% of such plans are bad)"
              % (d, s, 100 * p))
    print("RESULT " + json.dumps({"factors": [f[1] for f in found]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
