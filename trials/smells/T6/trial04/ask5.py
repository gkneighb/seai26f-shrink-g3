import sys, json
from ezr import Tbl, Tree, Num, csv


def labelled(t, row):
    return all(isinstance(row[c.at], (int, float)) and not isinstance(row[c.at], bool)
               for c in t.cols.y)


def best_path(tree, t):
    out = []
    node = tree
    while node.at is not None:
        a, b = node.yes, node.no
        c = t.cols.all[node.at]
        isnum = isinstance(c, Num)
        if b.mu < a.mu:
            out.append((c, ">" if isnum else "~=", node.v))
            node = b
        else:
            out.append((c, "<=" if isnum else "==", node.v))
            node = a
    return out, node


def main(file):
    t = Tbl(csv(file))
    rows = [r for r in t.rows if labelled(t, r)]
    names = [c.name for c in t.cols.y]
    if len(rows) < 2:
        print("Not enough labelled rows.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    smelly = [r for r in rows if any(r[c.at] >= 1 for c in t.cols.y)]
    print("%d of %d labelled methods are smelly (goals: %s)" %
          (len(smelly), len(rows), ", ".join(names)))
    tree = Tree(t, rows)
    path, leaf = best_path(tree, t)
    print("Best (smelliest) leaf: %d methods, mean distance to smelly %.3f" %
          (len(leaf.here.rows), leaf.mu))
    spec = {}
    order = []
    for c, op, v in path:
        if c.name not in spec:
            spec[c.name] = {"col": c, "lo": None, "hi": None, "val": None}
            order.append(c.name)
        s = spec[c.name]
        vals = [r[c.at] for r in rows if r[c.at] != "?"]
        if op == "==":
            s["val"] = v
        elif op == "~=":
            continue
        elif vals and all(isinstance(x, bool) for x in vals):
            s["val"] = bool(v >= 1) if op == "<=" else True
        elif op == "<=":
            s["hi"] = v if s["hi"] is None else min(s["hi"], v)
        else:
            nxt = [x for x in vals if x > v]
            lo = min(nxt) if nxt else v
            s["lo"] = lo if s["lo"] is None else max(s["lo"], lo)
    factors = []
    for n in order:
        s = spec[n]
        c = s["col"]
        vals = [r[c.at] for r in rows if isinstance(r[c.at], (int, float))
                and not isinstance(r[c.at], bool)]
        if s["val"] is not None:
            f = {"column": n, "value": s["val"]}
        elif s["lo"] is None and s["hi"] is None:
            continue
        else:
            lo = s["lo"] if s["lo"] is not None else (min(vals) if vals else s["hi"])
            hi = s["hi"] if s["hi"] is not None else (max(vals) if vals else s["lo"])
            f = {"column": n, "lo": lo, "hi": hi}
        factors.append(f)
        if len(factors) >= 6:
            break
    print("Smelly methods are characterised by:")
    for f in factors:
        if "value" in f:
            print("  %s = %s" % (f["column"], f["value"]))
        else:
            print("  %s in [%s, %s]" % (f["column"], f["lo"], f["hi"]))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1])
