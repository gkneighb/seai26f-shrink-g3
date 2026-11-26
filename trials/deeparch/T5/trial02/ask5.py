import sys
from ezr import Tbl, Tree, csv, adds, Num, the


def worst_path(t, tbl):
    """Walk to the leaf with the highest mean cost, noting the cuts taken."""
    best = [None, []]

    def go(n, path):
        if n.at is None:
            if best[0] is None or n.mu > best[0]:
                best[0], best[1] = n.mu, path
            return
        go(n.yes, path + [(n.at, n.v, True)])
        go(n.no, path + [(n.at, n.v, False)])
    go(t, [])
    return best


def main(file):
    tbl = Tbl(csv(file))
    g = tbl.cols.y[0]
    Y = lambda r: r[g.at]
    rows = [r for r in tbl.rows if r[g.at] != "?"]
    print("rows:", len(rows), " cost mean: %.3f sd: %.3f" % (
        adds([Y(r) for r in rows]).mu, adds([Y(r) for r in rows]).div()))
    t = Tree(tbl, rows, Y)
    t.show(tbl)
    mu, path = worst_path(t, tbl)
    print("most expensive leaf mean cost: %.3f" % mu)

    # per-column spread of mean cost across values
    spread = []
    for c in tbl.cols.x:
        d = {}
        for r in rows:
            d.setdefault(r[c.at], []).append(Y(r))
        ms = {v: sum(x) / len(x) for v, x in d.items() if len(x) >= 3}
        if len(ms) > 1:
            top = max(ms, key=ms.get)
            spread.append((max(ms.values()) - min(ms.values()), c, top, ms[top]))
    spread.sort(key=lambda s: -s[0])
    print("knob effects (spread of mean cost across values):")
    for s, c, top, m in spread:
        print("  %-22s spread %.3f  priciest value %s (mean %.3f)" % (
            c.name, s, top, m))

    factors, seen = [], set()
    for at, v, yes in path:
        c = tbl.cols.all[at]
        if yes and c.name not in seen:
            seen.add(c.name)
            factors.append({"column": c.name, "value": v})
    for s, c, top, m in spread:
        if len(factors) >= 6:
            break
        if c.name not in seen:
            seen.add(c.name)
            factors.append({"column": c.name, "value": top})
    factors = factors[:6]
    import json
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1])
