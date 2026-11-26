import sys, json
from ezr import Tbl, csv


def score(t, row):
    ys = [row[c.at] for c in t.cols.y]
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) and False for v in ys):
        ys = [v if isinstance(v, (int, float)) else 0 for v in ys]
    try:
        return t.disty(row)
    except Exception:
        return 1 - sum(ys) / max(1, len(ys))


def main(file, picks=None):
    t = Tbl(csv(file))
    idx = {id(r): i for i, r in enumerate(t.rows)}
    rows = t.rows
    if picks:
        rows = [t.rows[i] for i in picks if 0 <= i < len(t.rows)]
    ranked = sorted(rows, key=lambda r: (score(t, r), idx[id(r)]))
    top = ranked[:5]
    names = [c.name for c in t.cols.y]
    print("Smelliest methods (goals: %s), best first:" % ", ".join(names))
    for r in top:
        print("row %d: %s" % (idx[id(r)], {c.name: r[c.at] for c in t.cols.y}))
    print("RESULT " + json.dumps({"best": [idx[id(r)] for r in top]}))


if __name__ == "__main__":
    args = sys.argv[1:]
    picks = [int(a) for a in args[1:]] if len(args) > 1 else None
    main(args[0], picks)
