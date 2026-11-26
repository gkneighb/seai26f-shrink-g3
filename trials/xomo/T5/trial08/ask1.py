import sys
from ezr import Tbl, csv


def main(path, extra=None):
    t = Tbl(csv(path))
    # all goals are labelled in the csv; rank rows by distance to heaven
    scored = []
    for i, r in enumerate(t.rows):
        scored.append((t.disty(r), i))
    scored.sort()
    best = [i for _, i in scored[:5]]
    print("Best 5 plans (row numbers, distance to heaven; lower is better):")
    for d, i in scored[:5]:
        r = t.rows[i]
        print(i, round(d, 4), [round(r[c.at], 2) if isinstance(r[c.at], (int, float)) else r[c.at] for c in t.cols.y])
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py data.csv")
    main(sys.argv[1], sys.argv[2:])
