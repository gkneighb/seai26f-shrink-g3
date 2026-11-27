import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    tbl = Tbl(csv(path))
    goal = tbl.cols.y[0]
    idx = list(range(len(tbl.rows)))
    vals = [(tbl.rows[i][goal.at], i) for i in idx
            if tbl.rows[i][goal.at] != "?"]
    vals.sort()
    best = [i for _, i in vals[:5]]
    print("Cheapest past training configs (lowest %s):" % goal.name)
    names = tbl.cols.names
    for i in best:
        r = tbl.rows[i]
        print("row", i, "cost", r[goal.at])
        print("   ", {n: r[k] for k, n in enumerate(names) if k != goal.at})
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
