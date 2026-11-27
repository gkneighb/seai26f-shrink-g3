import sys, json
from ezr import Tbl, Tree, Num, csv


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def labelled(t, r):
    return all(num(r[c.at]) for c in t.cols.y)


def candidates(t, rows, c):
    vals = [r[c.at] for r in rows if r[c.at] != "?"]
    u = sorted(set(vals), key=lambda v: (str(type(v)), v))
    if len(u) > 40:
        step = (len(u) - 1) / 39.0
        u = [u[int(i * step)] for i in range(40)]
    return u


def main(file, idx):
    t = Tbl(csv(file))
    row0 = t.rows[idx]
    train = [r for i, r in enumerate(t.rows) if i != idx and labelled(t, r)]
    trees = [Tree(t, train, lambda r, at=c.at: r[at]) for c in t.cols.y] if train else []

    def score(r):
        return max([tr.leaf(t, r) for tr in trees] or [0])

    rng = {}
    for c in t.cols.x:
        vs = [r[c.at] for r in t.rows if num(r[c.at])]
        rng[c.at] = (max(vs) - min(vs)) if vs else 1
    cands = {c.at: candidates(t, train or t.rows, c) for c in t.cols.x}

    def cost(c, a, b):
        if num(a) and num(b):
            return abs(a - b) / (rng[c.at] or 1)
        return 1.0

    s0 = score(row0)
    thr = 0.5 if s0 >= 0.5 else s0 * 0.5
    cur = list(row0)
    cur_s = s0
    changes = {}
    done = s0 <= 0
    for _ in range(5):
        if done:
            break
        opts = []
        for c in t.cols.x:
            if c.name in changes:
                continue
            for v in cands[c.at]:
                if v == cur[c.at] or v == row0[c.at]:
                    continue
                r = list(cur)
                r[c.at] = v
                opts.append((score(r), cost(c, row0[c.at], v), c, v))
        ok = [o for o in opts if o[0] < thr]
        if ok:
            s, k, c, v = min(ok, key=lambda o: (o[1], o[0]))
            changes[c.name] = v
            cur[c.at] = v
            cur_s = s
            done = True
            break
        good = [o for o in opts if o[0] < cur_s]
        if not good:
            break
        s, k, c, v = max(good, key=lambda o: (cur_s - o[0]) / (o[1] + 1e-3))
        changes[c.name] = v
        cur[c.at] = v
        cur_s = s

    print("Row %d: current goals %s, model smell score %.2f" % (
        idx, {c.name: row0[c.at] for c in t.cols.y}, s0))
    if changes:
        print("Smallest change recommended%s:" % ("" if done else " (best effort, may not fully un-flag)"))
        for k, v in changes.items():
            print("  %s: %s -> %s" % (k, row0[t.cols.names.index(k)], v))
        print("Predicted smell score after change: %.2f" % cur_s)
    else:
        print("No change found that reduces the predicted smell.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], int(args[1]))
