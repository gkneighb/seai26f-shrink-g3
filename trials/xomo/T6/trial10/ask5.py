import sys, json
from ezr import Tbl, csv, Num


def candidates(vals):
    d = sorted(set(vals))
    if len(d) > 10:
        d = [d[int(i * (len(d) - 1) / 9)] for i in range(10)]
        d = sorted(set(d))
    return d


def score(inb, inr, nb, nr):
    b = inb / nb if nb else 0
    r = inr / nr if nr else 0
    if b <= r or inb < 3:
        return 0
    return b * b / (b + r + 1e-9)


def main(path, rows_wanted=None):
    tbl = Tbl(csv(path))
    rows = [r for r in tbl.rows if all(r[y.at] != "?" for y in tbl.cols.y)]
    ds = sorted(((tbl.disty(r), i) for i, r in enumerate(rows)), reverse=True)
    nbad = max(1, len(rows) // 4)
    badidx = {i for _, i in ds[:nbad]}
    bad = [rows[i] for i in range(len(rows)) if i in badidx]
    rest = [rows[i] for i in range(len(rows)) if i not in badidx]
    found = []
    for c in tbl.cols.x:
        a = c.at
        bv = [r[a] for r in bad if r[a] != "?"]
        rv = [r[a] for r in rest if r[a] != "?"]
        if not bv or not rv:
            continue
        best = None
        if isinstance(c, Num):
            cs = candidates(bv + rv)
            for i, lo in enumerate(cs):
                for hi in cs[i:]:
                    if lo == cs[0] and hi == cs[-1]:
                        continue
                    ib = sum(1 for v in bv if lo <= v <= hi)
                    ir = sum(1 for v in rv if lo <= v <= hi)
                    s = score(ib, ir, len(bv), len(rv))
                    if s > 0 and (best is None or s > best[0]):
                        best = (s, {"column": c.name, "lo": lo, "hi": hi}, ib, ir)
        else:
            for v in set(bv + rv):
                ib = sum(1 for x in bv if x == v)
                ir = sum(1 for x in rv if x == v)
                s = score(ib, ir, len(bv), len(rv))
                if s > 0 and (best is None or s > best[0]):
                    best = (s, {"column": c.name, "value": v}, ib, ir)
        if best:
            found.append((best, len(bv), len(rv)))
    found.sort(key=lambda t: -t[0][0])
    top = found[:6]
    print("Bad plans = worst quarter by distance to heaven (%d of %d labelled plans)."
          % (nbad, len(rows)))
    print("Features most common among bad plans, compared with the rest:")
    for (s, f, ib, ir), nb, nr in top:
        print("  %s: in %.0f%% of bad plans vs %.0f%% of others"
              % (json.dumps(f), 100 * ib / nb, 100 * ir / nr))
    print("RESULT " + json.dumps({"factors": [t[0][1] for t in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
