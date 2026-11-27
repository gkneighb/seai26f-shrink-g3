import sys
import json
from ezr import Tbl, csv, show


def load(path):
    return Tbl(csv(path))


def rank_rows(tbl, candidates):
    ys = tbl.cols.y

    def score(i):
        r = tbl.rows[i]
        if any(r[y.at] == "?" for y in ys):
            return float("inf")
        return tbl.disty(r)

    scored = [(score(i), i) for i in candidates]
    scored.sort(key=lambda p: p[0])
    return scored


def main(argv):
    tbl = load(argv[1])
    if len(argv) > 2:
        candidates = [int(a) for a in argv[2:]
                      if 0 <= int(a) < len(tbl.rows)]
    else:
        candidates = list(range(len(tbl.rows)))
    scored = rank_rows(tbl, candidates)
    top = scored[:5]
    print("Best plans by distance to heaven (0 = ideal) over "
          "effort, months, defects and risk together:")
    print("row  d2h  " + "  ".join(y.name for y in tbl.cols.y))
    for d, i in top:
        r = tbl.rows[i]
        print(i, show(d), " ".join(show(r[y.at]) for y in tbl.cols.y))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
