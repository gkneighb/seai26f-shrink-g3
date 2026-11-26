import sys
from ezr import csv, Num

POS = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
       "ATFD_method", "FDP_method", "CFNAMM_method", "CINT_method",
       "CDISP_method", "CM_method", "FANOUT_method", "NOAV_method"]
NEG = ["LAA_method"]


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def scores(names, rows):
    cols = []
    for n, sign in [(n, 1) for n in POS] + [(n, -1) for n in NEG]:
        if n in names:
            at = names.index(n)
            num = Num(n, at)
            for r in rows:
                v = r[at]
                if isinstance(v, (int, float)):
                    num.add(v)
            cols.append((at, num, sign))
    out = []
    for r in rows:
        s = 0.0
        for at, num, sign in cols:
            v = r[at]
            if isinstance(v, (int, float)):
                z = num.norm(v)
                s += z if sign > 0 else (1 - z)
        out.append(s)
    return out


def main(path):
    names, rows = load(path)
    sc = scores(names, rows)
    order = sorted(range(len(rows)), key=lambda i: -sc[i])
    picks = order[:12]
    print("Review these 12 methods (row numbers, most suspect first),")
    print("ranked by size/complexity/coupling indicators, no goal labels used:")
    for i in picks:
        print(i, round(sc[i], 3))
    print("RESULT " + __import__("json").dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
