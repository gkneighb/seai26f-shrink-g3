import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def best_for_column(c, rows, bad, base):
    at = c.at
    pairs = [(r[at], b) for r, b in zip(rows, bad) if r[at] != "?"]
    if len(pairs) < 10:
        return None
    minn = max(5, len(rows) // 10)
    best = None
    if isinstance(c, Num):
        vals = sorted(set(p[0] for p in pairs))
        if len(vals) > 16:
            cand = sorted(set(vals[int(i * (len(vals) - 1) / 15)] for i in range(16)))
        else:
            cand = vals
        for i, lo in enumerate(cand):
            for hi in cand[i:]:
                n = k = 0
                for v, b in pairs:
                    if lo <= v <= hi:
                        n += 1
                        k += b
                if n < minn:
                    continue
                p = k / n
                s = (p - base) * sqrt(n)
                if p > base and (best is None or s > best[0]):
                    best = (s, {"column": c.name, "lo": lo, "hi": hi}, p, n)
    else:
        for v in set(p[0] for p in pairs):
            n = sum(1 for x, b in pairs if x == v)
            k = sum(b for x, b in pairs if x == v)
            if n < minn:
                continue
            p = k / n
            s = (p - base) * sqrt(n)
            if p > base and (best is None or s > best[0]):
                best = (s, {"column": c.name, "value": v}, p, n)
    return best


def main(path, picks=None):
    tbl = Tbl(csv(path))
    ys = tbl.cols.y
    rows = [r for r in tbl.rows if all(r[y.at] != "?" for y in ys)]
    scores = [tbl.disty(r) for r in rows]
    order = sorted(scores)
    thr = order[int(len(order) * 0.75)]
    bad = [1 if s >= thr and s > order[0] else 0 for s in scores]
    base = sum(bad) / max(1, len(bad))
    print("Worst quarter of %d plans (by distance to heaven over %s)"
          % (len(rows), ", ".join(y.name for y in ys)))
    found = []
    for c in tbl.cols.x:
        b = best_for_column(c, rows, bad, base)
        if b:
            found.append(b)
    found.sort(key=lambda t: -t[0])
    found = found[:6]
    print("Base rate of bad plans: %.2f" % base)
    for s, f, p, n in found:
        print("%s -> %.0f%% bad among %d plans" % (json.dumps(f), 100 * p, n))
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in found]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
