import sys, json
import ezr
from ezr import Tbl, Tree, Num, csv, adds


def smelly(tbl):
    ys = [c.at for c in tbl.cols.y]
    return lambda r: 1 if any(r[a] == 1 for a in ys) else 0


def best_path(t, path=()):
    """Return (mu, path) of the smelliest leaf with enough rows."""
    if t.at is None:
        return (t.mu if len(t.here.rows) >= ezr.the.leaf else -1, path)
    a = best_path(t.yes, path + ((t.at, t.v, True),))
    b = best_path(t.no, path + ((t.at, t.v, False),))
    return a if a[0] >= b[0] else b


def factors_from(tbl, path):
    cons = {}
    for at, v, yes in path:
        lo, hi = cons.get(at, (-ezr.huge, ezr.huge))
        if yes:
            hi = min(hi, v)
        else:
            vals = sorted(set(r[at] for r in tbl.rows
                              if r[at] != "?" and r[at] > v))
            lo = max(lo, vals[0] if vals else v)
        cons[at] = (lo, hi)
    out = []
    for at, (lo, hi) in cons.items():
        vals = [float(r[at]) for r in tbl.rows if r[at] != "?"]
        name = tbl.cols.all[at].name
        lo = min(vals) if lo == -ezr.huge else lo
        hi = max(vals) if hi == ezr.huge else hi
        out.append({"column": name, "lo": float(lo) if isinstance(lo, float) else int(lo),
                    "hi": float(hi) if isinstance(hi, float) else int(hi)})
    return out[:6]


def main(file):
    tbl = Tbl(csv(file))
    Y = smelly(tbl)
    n = len(tbl.rows)
    k = sum(Y(r) for r in tbl.rows)
    print("rows", n, "smelly", k)
    tree = Tree(tbl, tbl.rows, Y, Num)
    tree.show(tbl)
    mu, path = best_path(tree)
    print("smelliest leaf: rate %.2f" % mu)
    facs = factors_from(tbl, path)
    for f in facs:
        print("  %s in [%s, %s]" % (f["column"], f["lo"], f["hi"]))
    print("RESULT " + json.dumps({"factors": facs}))


if __name__ == "__main__":
    main(sys.argv[1])
