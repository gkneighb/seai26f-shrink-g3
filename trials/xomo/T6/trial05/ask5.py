import sys, json
from ezr import Tbl, csv, Num


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def candidates(vals):
    d = sorted(set(vals))
    if len(d) > 12:
        d = sorted(set(d[min(len(d) - 1, int(i * len(d) / 12))] for i in range(12)) | {d[-1]})
    return d


def best_for(col, rows, bad, nb, ng):
    at = col.at
    pairs = [(r[at], b) for r, b in zip(rows, bad) if r[at] != "?"]
    if not pairs:
        return None
    n = len(rows)
    out = None
    if isinstance(col, Num):
        vals = [p[0] for p in pairs if num(p[0])]
        if not vals:
            return None
        cs = candidates(vals)
        for i, lo in enumerate(cs):
            for hi in cs[i:]:
                if lo == cs[0] and hi == cs[-1]:
                    continue
                inn = [b for v, b in pairs if num(v) and lo <= v <= hi]
                if len(inn) < max(5, 0.05 * n):
                    continue
                nbi = sum(inn)
                s = nbi / nb - (len(inn) - nbi) / ng
                if out is None or s > out[0] + 1e-12:
                    out = (s, {"column": col.name, "lo": lo, "hi": hi}, len(inn), nbi)
    else:
        for v in set(p[0] for p in pairs):
            inn = [b for x, b in pairs if x == v]
            if len(inn) < max(5, 0.05 * n):
                continue
            nbi = sum(inn)
            s = nbi / nb - (len(inn) - nbi) / ng
            if out is None or s > out[0]:
                out = (s, {"column": col.name, "value": v}, len(inn), nbi)
    return out


def main(path):
    t = Tbl(csv(path))
    rows = [r for r in t.rows if all(num(r[c.at]) for c in t.cols.y)]
    if len(rows) < 8:
        print("Not enough labelled plans.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    ds = [t.disty(r) for r in rows]
    thr = sorted(ds)[int(len(ds) * 0.75)]
    bad = [1 if d >= thr and d > min(ds) else 0 for d in ds]
    nb = sum(bad) or 1
    ng = (len(bad) - sum(bad)) or 1
    res = []
    for c in t.cols.x:
        b = best_for(c, rows, bad, nb, ng)
        if b and b[0] > 0:
            res.append(b)
    res.sort(key=lambda z: -z[0])
    res = res[:6]
    print("Bad plans = worst quarter by distance to heaven (%d of %d)." % (sum(bad), len(rows)))
    print("Settings most over-represented among bad plans:")
    for s, f, n, nbi in res:
        print("  %s  (score %.2f; %d plans, %d bad = %.0f%%)" % (
            json.dumps(f), s, n, nbi, 100.0 * nbi / n))
    print("RESULT " + json.dumps({"factors": [r[1] for r in res]}))


if __name__ == "__main__":
    main(sys.argv[1])
