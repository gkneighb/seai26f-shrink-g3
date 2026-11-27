import sys, json, itertools
from statistics import median
from ezr import Tbl, csv


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks=None):
    tbl = Tbl(csv(path))
    goal = tbl.cols.y[0]
    rows = tbl.rows
    i = int(picks[0])
    row = rows[i]
    known = [r for r in rows if num(r[goal.at])]
    med = median(r[goal.at] for r in known)
    cur = row[goal.at]
    print("Row %d: %s = %s; typical (median) = %s" % (i, goal.name, cur, med))
    if num(cur) and cur <= med:
        print("This config is already at or under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    train = [r for r in known if r is not row]

    def predict(r, k=5):
        near = sorted(train, key=lambda t: tbl.distx(r, t))[:k]
        ws = [1.0 / (tbl.distx(r, t) + 1e-3) for t in near]
        return sum(w * t[goal.at] for w, t in zip(ws, near)) / sum(ws)

    def size(changes):
        return sum(tbl.cols.all[a].dist(row[a], v) for a, v in changes.items())

    def apply(changes):
        r = list(row)
        for a, v in changes.items():
            r[a] = v
        return r

    cands = {}
    for c in tbl.cols.x:
        vs = sorted(set(r[c.at] for r in rows if r[c.at] != "?"), key=str)
        cands[c.at] = [v for v in vs if v != row[c.at]]

    singles = []
    for a, vs in cands.items():
        for v in vs:
            ch = {a: v}
            p = predict(apply(ch))
            singles.append((p, size(ch), a, v))
    ok = [s for s in singles if s[0] < med]
    best = None
    if ok:
        p, sz, a, v = min(ok, key=lambda s: (s[1], s[0]))
        best = ({a: v}, p)
    else:
        top = {}
        for p, sz, a, v in sorted(singles, key=lambda s: s[0]):
            if len(top.setdefault(a, [])) < 3:
                top[a].append(v)
        opts = []
        for a1, a2 in itertools.combinations(top, 2):
            for v1 in top[a1]:
                for v2 in top[a2]:
                    ch = {a1: v1, a2: v2}
                    opts.append((size(ch), ch))
        opts.sort(key=lambda t: t[0])
        found = None
        for sz, ch in opts:
            p = predict(apply(ch))
            if p < med:
                found = (ch, p)
                break
        if found:
            best = found
        elif singles:
            p, sz, a, v = min(singles, key=lambda s: s[0])
            best = ({a: v}, p)
    if best is None:
        print("No knob change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ch, p = best
    names = tbl.cols.names
    out = {names[a]: v for a, v in ch.items()}
    print("Smallest recommended change (predicted bill %.4g vs typical %.4g):" % (p, med))
    for a, v in ch.items():
        print("  %s: %s -> %s" % (names[a], row[a], v))
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
