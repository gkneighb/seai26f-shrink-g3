import sys, json
from ezr import csv, Tbl, Tree, Sym


def best_path(t, tbl):
    """Return (mu, path) for the leaf with the lowest disty."""
    if t.at is None:
        return t.mu, []
    c = tbl.cols.all[t.at]
    my, py = best_path(t.yes, tbl)
    mn, pn = best_path(t.no, tbl)
    if my <= mn:
        return my, [(c, True, t.v)] + py
    return mn, [(c, False, t.v)] + pn


def factors_from(path, tbl):
    seen, order = {}, []
    for c, yes, v in path:
        if c.name not in seen:
            vals = [r[c.at] for r in tbl.rows if r[c.at] != "?"]
            seen[c.name] = {"c": c, "lo": min(vals), "hi": max(vals), "val": None}
            order.append(c.name)
        d = seen[c.name]
        if isinstance(c, Sym):
            if yes:
                d["val"] = v
        elif yes:
            d["hi"] = min(d["hi"], v)
        else:
            d["lo"] = max(d["lo"], v)
    out = []
    for n in order[:6]:
        d = seen[n]
        if isinstance(d["c"], Sym):
            if d["val"] is not None:
                out.append({"column": n, "value": d["val"]})
        else:
            out.append({"column": n, "lo": d["lo"], "hi": d["hi"]})
    return out


def main(file):
    tbl = Tbl(csv(file))
    t = Tree(tbl, tbl.rows)
    t.show(tbl)
    mu, path = best_path(t, tbl)
    print("Smelliest leaf (disty %.3f) is reached by:" % mu)
    for c, yes, v in path:
        op = (" == " if yes else " ~= ") if isinstance(c, Sym) else (" <= " if yes else " > ")
        print("  " + c.name + op + str(v))
    fs = factors_from(path, tbl)
    print("RESULT " + json.dumps({"factors": fs}))


if __name__ == "__main__":
    main(sys.argv[1])
