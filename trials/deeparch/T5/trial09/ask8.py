import sys, json
from ezr import csv, Tbl


def load(path):
    return Tbl(csv(path))


def median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


def main(path, idx):
    t = load(path)
    rows = t.rows
    goal = t.cols.y[0]
    xs = t.cols.x
    gi = goal.at
    med = median([r[gi] for r in rows])
    row = rows[idx]
    print("median %s = %s; row %d costs %s" % (goal.name, med, idx, row[gi]))
    if row[gi] < med:
        print("Already under the typical cost; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    best = None
    for r in rows:
        if r is row or r[gi] >= med:
            continue
        diff = [c for c in xs if r[c.at] != row[c.at]]
        d = 0.0
        for c in diff:
            sd = c.div() or 1
            d += abs(r[c.at] - row[c.at]) / sd
        key = (len(diff), d, r[gi])
        if best is None or key < best[0]:
            best = (key, r, diff)
    if best is None:
        print("No cheaper configuration found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    _, r, diff = best
    changes = {c.name: r[c.at] for c in diff}
    print("Smallest change found (from an observed run costing %s, under median %s):" % (r[gi], med))
    for c in diff:
        print("  %s: %s -> %s" % (c.name, row[c.at], r[c.at]))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
