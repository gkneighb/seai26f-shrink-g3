import sys, json
from ezr import csv, Tbl


def tiebreak(t, row, idx):
    s = 0.0
    for j in idx:
        v = row[j]
        if v == "?":
            continue
        n = t.cols.all[j].norm(v)
        if n != "?":
            s += n
    return s


def main(path):
    t = Tbl(csv(path))
    names = t.cols.names
    idx = [names.index(n) for n in
           ("ATFD_method", "LOC_method", "CYCLO_method", "FDP_method",
            "MAXNESTING_method", "CC_method") if n in names]
    scored = []
    for i, r in enumerate(t.rows):
        scored.append((t.disty(r), -tiebreak(t, r, idx), i))
    scored.sort()
    best = [i for _, _, i in scored[:5]]
    print("Smelliest methods (row numbers, from 0), best first:")
    for i in best:
        r = t.rows[i]
        print("row", i, "Is_LM+=", r[names.index("Is_LM+")],
              "Is_FE+=", r[names.index("Is_FE+")])
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1])
