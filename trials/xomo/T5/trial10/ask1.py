import sys
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    scored = sorted(((t.disty(r), i) for i, r in enumerate(t.rows)))
    best = [i for _, i in scored[:5]]
    print("Top 5 plans by distance to heaven over effort, months, defects, risk:")
    names = [c.name for c in t.cols.y]
    for d, i in scored[:5]:
        vals = [t.rows[i][c.at] for c in t.cols.y]
        print(i, round(d, 4), dict(zip(names, vals)))
    return best


if __name__ == "__main__":
    import json
    best = main(sys.argv[1], sys.argv[2:])
    print("RESULT " + json.dumps({"best": best}))
