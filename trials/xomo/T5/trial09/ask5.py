import sys, json
from ezr import Tbl, csv, Num


def analyse(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    if picks:
        rows = [rows[i] for i in picks if 0 <= i < len(rows)]
    ys = [tbl.disty(r) for r in rows]
    srt = sorted(ys)
    cut = srt[(2 * len(srt)) // 3]
    bad = [y > cut for y in ys]
    nb = sum(bad) or 1
    print("rows: %d, bad (worst third by distance to heaven): %d" % (len(rows), sum(bad)))
    cands = []
    for c in tbl.cols.x:
        pts = [(r[c.at], b) for r, b in zip(rows, bad) if r[c.at] != "?"]
        if not pts:
            continue
        vals = sorted(set(p[0] for p in pts))
        best = None
        def score(sel_n, tp):
            if sel_n == 0 or tp == 0:
                return 0
            prec = tp / sel_n
            base = nb / len(rows)
            if prec <= base:
                return 0
            return (tp * tp) / (sel_n * nb) * (prec - base)
        if isinstance(c, Num):
            if len(vals) > 24:
                vals = [vals[int(i * (len(vals) - 1) / 23)] for i in range(24)]
                vals = sorted(set(vals))
            for i in range(len(vals)):
                for j in range(i, len(vals)):
                    lo, hi = vals[i], vals[j]
                    sel = [b for v, b in pts if lo <= v <= hi]
                    s = score(len(sel), sum(sel))
                    if best is None or s > best[0]:
                        best = (s, {"column": c.name, "lo": lo, "hi": hi}, len(sel), sum(sel))
        else:
            for v in vals:
                sel = [b for x, b in pts if x == v]
                s = score(len(sel), sum(sel))
                if best is None or s > best[0]:
                    best = (s, {"column": c.name, "value": v}, len(sel), sum(sel))
        if best and best[0] > 0:
            cands.append(best)
    cands.sort(key=lambda t: -t[0])
    top = cands[:6]
    for s, f, n, tp in top:
        print("%s: %d rows match, %d of them bad (%.0f%%), score %.3f" %
              (f["column"], n, tp, 100 * tp / max(n, 1), s))
    return [f for _, f, _, _ in top]


def main():
    path = sys.argv[1]
    picks = [int(a) for a in sys.argv[2:]] or None
    factors = analyse(path, picks)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
