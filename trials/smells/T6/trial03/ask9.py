import sys, json
from ezr import Tbl, csv, srand, the, some


def load(path):
    return Tbl(csv(path))


def strangeness(tbl, cand, cap=400):
    srand(the.seed)
    rows = tbl.rows
    ref = rows if len(rows) <= cap + 200 else some(rows, cap)
    out = []
    for i in cand:
        r = rows[i]
        tot, n = 0.0, 0
        for o in ref:
            if o is r:
                continue
            tot += tbl.distx(r, o)
            n += 1
        out.append((tot / n if n else 0.0, i))
    return out


def main(argv):
    tbl = load(argv[1])
    n = len(tbl.rows)
    if len(argv) > 2:
        cand = [int(a) for a in argv[2:] if a.strip().lstrip("-").isdigit()]
        cand = [i for i in cand if 0 <= i < n]
    else:
        cand = list(range(n))
    sc = strangeness(tbl, cand)
    sc.sort(key=lambda t: (-t[0], t[1]))
    top = sc[:5]
    print("Methods least like the rest of the codebase (mean distance over the "
          "x metrics to other methods; high = odd, possible generated code):")
    for d, i in top:
        print("row %d: mean distance %.3f" % (i, d))
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
