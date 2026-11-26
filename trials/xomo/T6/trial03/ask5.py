import sys
import json
from ezr import Tbl, csv, Num, show


def load(path):
    return Tbl(csv(path))


def best_range(vals, flags, nbad, ngood):
    """vals: list of numbers; flags: True if bad. Return (score, lo, hi)."""
    dist = sorted(set(vals))
    if len(dist) > 12:
        s = sorted(vals)
        cand = sorted(set(s[min(len(s) - 1, len(s) * k // 10)] for k in range(0, 11)))
        cand = sorted(set(cand + [s[0], s[-1]]))
    else:
        cand = dist
    best = None
    n = len(cand)
    for w in range(n):
        for a in range(n - w):
            lo, hi = cand[a], cand[a + w]
            if w == n - 1:
                continue
            b = g = 0
            for v, f in zip(vals, flags):
                if lo <= v <= hi:
                    if f:
                        b += 1
                    else:
                        g += 1
            sc = b / nbad - g / ngood
            if b >= 2 and (best is None or sc > best[0] + 1e-12):
                best = (sc, lo, hi, b, g)
    return best


def analyse(tbl):
    rows = [r for r in tbl.rows
            if all(r[y.at] != "?" for y in tbl.cols.y)]
    scored = sorted(((tbl.disty(r), i) for i, r in enumerate(rows)),
                    key=lambda p: p[0])
    cut = int(len(rows) * 0.75)
    badset = set(i for _, i in scored[cut:])
    flags = [i in badset for i in range(len(rows))]
    nbad = max(1, sum(flags))
    ngood = max(1, len(rows) - sum(flags))
    out = []
    for c in tbl.cols.x:
        pairs = [(r[c.at], f) for r, f in zip(rows, flags) if r[c.at] != "?"]
        if not pairs:
            continue
        if isinstance(c, Num):
            res = best_range([p[0] for p in pairs], [p[1] for p in pairs],
                             nbad, ngood)
            if res:
                sc, lo, hi, b, g = res
                if lo == hi:
                    item = {"column": c.name, "value": lo}
                else:
                    item = {"column": c.name, "lo": lo, "hi": hi}
                out.append((sc, item, b, g))
        else:
            for v in set(p[0] for p in pairs):
                b = sum(1 for x, f in pairs if x == v and f)
                g = sum(1 for x, f in pairs if x == v and not f)
                if b >= 2:
                    out.append((b / nbad - g / ngood,
                                {"column": c.name, "value": v}, b, g))
    out.sort(key=lambda t: -t[0])
    chosen, seen = [], set()
    for sc, item, b, g in out:
        if item["column"] in seen or sc <= 0:
            continue
        seen.add(item["column"])
        chosen.append((sc, item, b, g))
        if len(chosen) == 6:
            break
    return chosen, nbad, ngood


def main(argv):
    tbl = load(argv[1])
    chosen, nbad, ngood = analyse(tbl)
    print("Bad plans = worst quarter by distance to heaven over %s (%d bad, %d other)."
          % (", ".join(y.name for y in tbl.cols.y), nbad, ngood))
    print("What the bad plans have in common (most telling first):")
    for sc, item, b, g in chosen:
        if "lo" in item:
            desc = "%s in %s..%s" % (item["column"], show(item["lo"]), show(item["hi"]))
        else:
            desc = "%s = %s" % (item["column"], show(item["value"]))
        print("  %s: holds for %d%% of bad plans vs %d%% of the others"
              % (desc, round(100 * b / nbad), round(100 * g / ngood)))
    print("RESULT " + json.dumps({"factors": [c[1] for c in chosen]}))


if __name__ == "__main__":
    main(sys.argv)
