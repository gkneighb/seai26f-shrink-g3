import sys, json
from ezr import Tbl, csv


def score(tbl, row):
    # distance to heaven over the goal columns; missing goals count as worst
    ys = tbl.cols.y
    if any(row[y.at] == "?" for y in ys):
        return 1e9
    return tbl.disty(row)


def rank(tbl):
    names = tbl.cols.names
    def idx(n):
        return names.index(n) if n in names else None
    loc, cyc = idx("LOC_method"), idx("CYCLO_method")
    def num(r, k):
        if k is None: return 0
        v = r[k]
        return v if isinstance(v, (int, float)) else 0
    order = list(range(len(tbl.rows)))
    order.sort(key=lambda i: (score(tbl, tbl.rows[i]),
                              -num(tbl.rows[i], loc),
                              -num(tbl.rows[i], cyc), i))
    return order


def main(argv):
    tbl = Tbl(csv(argv[1]))
    order = rank(tbl)
    names = tbl.cols.names
    gl = [y.at for y in tbl.cols.y]
    print("Smelliest methods (row numbers from 0), best first:")
    for i in order[:5]:
        r = tbl.rows[i]
        print("row", i, {names[a]: r[a] for a in gl},
              "LOC", r[names.index("LOC_method")]
              if "LOC_method" in names else "?")
    if len(argv) > 2:
        for s in argv[2:]:
            try:
                i = int(s)
                r = tbl.rows[i]
                print("row", i, {names[a]: r[a] for a in gl},
                      "rank", order.index(i))
            except (ValueError, IndexError):
                print("bad row", s)
    print("RESULT " + json.dumps({"best": order[:5]}))


if __name__ == "__main__":
    main(sys.argv)
