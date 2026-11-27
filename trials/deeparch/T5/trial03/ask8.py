import sys, json
from ezr import csv, Tbl


def load(file):
    t = Tbl(csv(file))
    names = t.cols.names
    xs = [c.at for c in t.cols.x]
    gy = t.cols.y[0].at
    return t, names, xs, gy


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


def recommend(file, n):
    t, names, xs, gy = load(file)
    rows = [r for r in t.rows if r[gy] != "?"]
    med = median([r[gy] for r in rows])
    row = t.rows[n]
    cost = row[gy]
    print("typical (median) %s = %s" % (names[gy], med))
    print("row %d cost = %s" % (n, cost))
    if cost == "?" or cost <= med:
        print("row is already at or under typical; no change needed")
        return {}
    rng = {}
    for a in xs:
        vals = [r[a] for r in rows if r[a] != "?"]
        rng[a] = (max(vals) - min(vals)) or 1
    best = None
    for r in rows:
        if r[gy] >= med:
            continue
        diff = [a for a in xs if r[a] != row[a] and r[a] != "?"]
        d = sum(abs(r[a] - row[a]) / rng[a] if isinstance(r[a], (int, float)) else 1
                for a in diff)
        key = (len(diff), d, r[gy])
        if best is None or key < best[0]:
            best = (key, r, diff)
    if best is None:
        print("no cheaper configuration found")
        return {}
    _, r, diff = best
    ch = {names[a]: r[a] for a in diff}
    print("smallest change found (from an observed run costing %s):" % r[gy])
    for a in diff:
        print("  %s: %s -> %s" % (names[a], row[a], r[a]))
    return ch


def main():
    file = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ch = recommend(file, n)
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main()
