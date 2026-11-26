import sys, json
from ezr import csv, Tbl


def load(file):
    rows = list(csv(file))
    return Tbl(rows), rows[1:]


def cheapest(file, only=None, k=5):
    tbl, data = load(file)
    y = tbl.cols.y[0]
    cands = []
    for n, r in enumerate(data):
        if only is not None and n not in only:
            continue
        v = r[y.at]
        if v == "?" or not isinstance(v, (int, float)):
            continue
        cands.append((v, n))
    cands.sort()
    vals = [v for v, _ in cands]
    med = vals[len(vals) // 2] if vals else None
    print("Cheapest past training configs (lowest %s):" % y.name)
    if med is not None:
        print("median bill over %d rows: %s" % (len(vals), med))
    names = tbl.cols.names
    top = cands[:k]
    for v, n in top:
        r = data[n]
        cfg = ", ".join("%s=%s" % (c.name, r[c.at]) for c in tbl.cols.x)
        print("row %d: bill=%s | %s" % (n, v, cfg))
    return [n for _, n in top]


def main():
    file = sys.argv[1]
    only = None
    if len(sys.argv) > 2:
        only = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    only.add(int(p))
                except ValueError:
                    pass
    best = cheapest(file, only)
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
