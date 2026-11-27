import sys, json
from ezr import csv, Tbl, Tree, the


def leaves(t, path, out):
    if t.at is None:
        out.append((t.mu, path))
        return
    leaves(t.yes, path + [(t.at, "<=", t.v)], out)
    leaves(t.no, path + [(t.at, ">", t.v)], out)


def plan(tbl, row, path, nin, vals, sds):
    lo, hi = {}, {}
    for at, op, v in path:
        if op == "<=":
            hi[at] = min(hi.get(at, v), v)
        else:
            lo[at] = max(lo.get(at, v), v)
    ch, cost = {}, 0.0
    for at in set(lo) | set(hi):
        x = row[at]
        new = x
        if at in hi and x > hi[at]:
            new = hi[at]
        if at in lo and new <= lo[at]:
            cand = [u for u in vals[at] if u > lo[at]]
            if not cand:
                return None
            new = min(cand)
        if at in hi and new > hi[at]:
            return None
        if new != x:
            ch[at] = new
            cost += abs(new - x) / (sds[at] + 1e-9)
    return len(ch), cost, ch


def main():
    rows = list(csv(sys.argv[1]))
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    tbl = Tbl(rows)
    names = tbl.cols.names
    nin = len(names) - 2
    row = tbl.rows[idx]
    print("Row %d: Is_LM+=%s Is_FE+=%s" % (idx, row[nin], row[nin + 1]))
    if row[nin] == 0 and row[nin + 1] == 0:
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    Y = lambda r: r[nin] + r[nin + 1]
    tree = Tree(tbl, tbl.rows, Y)
    vals = [sorted(set(r[j] for r in tbl.rows if r[j] != "?" and isinstance(r[j], (int, float))))
            for j in range(nin)]
    sds = [tbl.cols.all[j].div() if hasattr(tbl.cols.all[j], "div") else 1 for j in range(nin)]
    out = []
    leaves(tree, [], out)
    best_mu = min(m for m, _ in out)
    target = 0 if best_mu <= 0 else best_mu
    cands = []
    for mu, path in out:
        if mu <= target + 1e-12:
            p = plan(tbl, row, path, nin, vals, sds)
            if p and p[2]:
                cands.append(p)
    if not cands:
        print("No unflagged region found in the learned tree.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    cands.sort(key=lambda p: (p[0], p[1]))
    _, _, ch = cands[0]
    changes = {names[a]: v for a, v in ch.items()}
    print("Smallest change found (learned from similar methods in the data):")
    for a, v in ch.items():
        print("  %s: %s -> %s" % (names[a], row[a], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
