import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def rank_rows(t):
    # all rows have labelled goals in the csv; disty = distance to heaven over goals
    scored = [(t.disty(r), i) for i, r in enumerate(t.rows)]
    scored.sort()
    return scored


def main(argv):
    t = load(argv[1])
    scored = rank_rows(t)
    top = scored[:5]
    names = [c.name for c in t.cols.y]
    print("Best plans (lowest distance to heaven over %s):" % ", ".join(names))
    for d, i in top:
        goals = [t.rows[i][c.at] for c in t.cols.y]
        print("row %d d2h=%.3f goals=%s" % (i, d, goals))
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
