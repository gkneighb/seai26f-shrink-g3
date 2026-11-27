import sys, json
from ezr import Tbl, csv, Num, Sym, Tree


def load(path):
    return Tbl(csv(path))


def leaves_with_paths(node, tbl, path, out):
    if node.at is None:
        out.append((node.mu, list(path)))
        return
    c = tbl.cols.all[node.at]
    path.append((c, True, node.v))
    leaves_with_paths(node.yes, tbl, path, out)
    path.pop()
    path.append((c, False, node.v))
    leaves_with_paths(node.no, tbl, path, out)
    path.pop()


def ok(c, x, yes, v):
    h = c.holds(x, v)
    return h if yes else (not h)


def plan_for_leaf(tbl, row, path, vals):
    cons = {}
    for c, yes, v in path:
        cons.setdefault(c.at, (c, []))[1].append((yes, v))
    changes, cost = {}, 0.0
    for at, (c, cs) in cons.items():
        cur = row[at]
        if all(ok(c, cur, y, v) for y, v in cs):
            continue
        cands = [x for x in vals[at] if all(ok(c, x, y, v) for y, v in cs)]
        if not cands:
            return None
        if isinstance(c, Num) and cur != "?":
            x = min(cands, key=lambda z: abs(c.norm(z) - c.norm(cur)))
            d = abs(c.norm(x) - c.norm(cur))
        else:
            x = cands[0]
            d = 1.0
        changes[c.name] = x
        cost += d
    return len(changes), cost, changes


def main(argv):
    t = load(argv[1])
    i = int(argv[2])
    rat = [c.at for c in t.cols.y if c.name == "RISKS-"][0]
    known = [r for r in t.rows if r[rat] != "?"]
    risks = sorted(r[rat] for r in known)
    n = len(risks)
    k = max(1, n // 4)
    cutoff = risks[n - k]
    row = t.rows[i]
    print("Riskiest quarter: RISKS- >= %s" % cutoff)
    print("Row %d has RISKS- = %s" % (i, row[rat]))
    if row[rat] == "?" or row[rat] < cutoff:
        print("This plan is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    tree = Tree(t, known, Y=lambda r: r[rat])
    lv = []
    leaves_with_paths(tree, t, [], lv)
    vals = {}
    for c in t.cols.x:
        vals[c.at] = sorted({r[c.at] for r in t.rows if r[c.at] != "?"},
                            key=lambda z: (str(type(z)), z))
    best = None
    for mu, path in lv:
        if mu >= cutoff:
            continue
        p = plan_for_leaf(t, row, path, vals)
        if p is None:
            continue
        key = (p[0], p[1], mu)
        if best is None or key < best[0]:
            best = (key, p[2], mu)
    if best is None:
        print("No small change found that leaves the riskiest quarter.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    changes = best[1]
    print("Smallest change found (leaf predicts RISKS- ~ %.3f, below %s):"
          % (best[2], cutoff))
    for name, v in changes.items():
        cur = row[[c.at for c in t.cols.all if c.name == name][0]]
        print("  %s: %s -> %s" % (name, cur, v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv)
