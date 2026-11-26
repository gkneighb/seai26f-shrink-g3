import sys
import json
from ezr import Tbl, csv


def num(v):
    if v == "?" or isinstance(v, str):
        return 0.0
    return float(v)


def rank_rows(path, subset=None):
    tbl = Tbl(csv(path))
    names = tbl.cols.names
    idx = {n: i for i, n in enumerate(names)}
    proxies = [idx[n] for n in ("LOC_method", "CYCLO_method", "ATFD_method") if n in idx]
    cols = {i: tbl.cols.all[i] for i in proxies}
    scored = []
    for n, row in enumerate(tbl.rows):
        if subset is not None and n not in subset:
            continue
        d = tbl.disty(row)
        tie = 0.0
        for i in proxies:
            v = row[i]
            if v != "?":
                tie += cols[i].norm(num(v))
        scored.append((d, -tie, n))
    scored.sort()
    return scored, tbl


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = {int(a) for a in sys.argv[2:]}
    scored, tbl = rank_rows(path, subset)
    best = [n for _, _, n in scored[:5]]
    print("Smelliest methods (best first; row numbers from 0):")
    for d, _, n in scored[:5]:
        r = tbl.rows[n]
        print("row %d  distance-to-heaven %.3f  LM+=%s FE+=%s" % (n, d, r[-2], r[-1]))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
