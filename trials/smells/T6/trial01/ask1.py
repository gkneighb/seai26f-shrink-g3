import sys, json
from ezr import csv


def num(v):
    if v == "?" or isinstance(v, str):
        return 0.0
    return float(v)


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def rank(names, rows, only=None):
    goals = [i for i, n in enumerate(names) if n.endswith("+")]
    size = [names.index(n) for n in ("LOC_method", "CYCLO_method", "ATFD_method")
            if n in names]
    idx = range(len(rows)) if only is None else only
    scored = []
    for r in idx:
        row = rows[r]
        g = sum(num(row[i]) for i in goals)
        s = sum(num(row[i]) for i in size)
        scored.append((-g, -s, r))
    scored.sort()
    return [(r, -g) for g, s, r in scored]


def main():
    names, rows = load(sys.argv[1])
    only = None
    if len(sys.argv) > 2:
        only = [int(x) for a in sys.argv[2:] for x in a.replace(",", " ").split()]
        only = [r for r in only if 0 <= r < len(rows)]
    ranked = rank(names, rows, only)
    top = ranked[:5]
    print("Smelliest methods (row, number of smells among LM+/FE+):")
    for r, g in top:
        print("row %d: smells=%d" % (r, g))
    print("RESULT " + json.dumps({"best": [r for r, _ in top]}))


if __name__ == "__main__":
    main()
