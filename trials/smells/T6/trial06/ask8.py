import sys
import json
import ezr


def load(path):
    return list(ezr.csv(path))


def make_dist(t, cols):
    def enc(row):
        out = []
        for c in cols:
            v = row[c.at]
            if isinstance(c, ezr.Num):
                out.append(c.norm(v) if v != "?" else "?")
            else:
                out.append(v)
        return out

    def dist(a, b):
        d = 0.0
        for c, x, y in zip(cols, a, b):
            if isinstance(c, ezr.Num):
                if x == "?" or y == "?":
                    g = 0.5
                else:
                    g = abs(x - y)
            else:
                g = 0.0 if (x == y and x != "?") else 1.0
            d += g * g
        return d
    return enc, dist


def explain(header, rows, ri, k=7, cap=600, nq=12):
    t = ezr.Tbl([header] + rows)
    ys = t.cols.y
    xs = t.cols.x
    target = rows[ri]
    known = [r for i, r in enumerate(rows) if i != ri and
             all(r[c.at] != "?" for c in ys)]
    if len(known) > cap:
        known = ezr.some(known, cap)
    enc, dist = make_dist(t, xs)
    pool = [(enc(r), [float(r[c.at]) for c in ys]) for r in known]

    def score(row):
        if not pool:
            return 0.0
        e = enc(row)
        near = sorted(pool, key=lambda p: dist(e, p[0]))[:k]
        return max(sum(p[1][j] for p in near) / len(near)
                   for j in range(len(ys)))

    cur = [target[c.at] for c in ys]
    flagged = any(v != "?" and float(v) > 0 for v in cur)
    if not flagged:
        return {}, 0.0, "already unflagged"

    # candidate values per column and change cost
    cands = []
    for c in xs:
        vals = sorted({r[c.at] for r in rows if r[c.at] != "?"},
                      key=lambda v: (isinstance(v, str), str(v)
                                     if isinstance(v, str) else v))
        if isinstance(c, ezr.Num):
            nums = [v for v in vals if isinstance(v, (int, float))]
            if not nums:
                continue
            if len(nums) > nq:
                nums = sorted({nums[int((len(nums) - 1) * q / nq)]
                               for q in range(nq + 1)})
            rng = (max(nums) - min(nums)) or 1
            for v in nums:
                if v != target[c.at]:
                    base = target[c.at]
                    cost = (abs(v - base) / rng) if base != "?" else 1
                    cands.append((cost, c.at, v))
        else:
            for v in vals:
                if v != target[c.at]:
                    cands.append((1.0, c.at, v))

    # single changes, cheapest first
    best = None
    for cost, at, v in sorted(cands, key=lambda z: (z[0], z[1])):
        r = list(target)
        r[at] = v
        if score(r) < 0.5:
            best = (cost, {at: v})
            break
    if best:
        return {header[a]: v for a, v in best[1].items()}, best[0], "single"

    # greedy multi-change
    r = list(target)
    changes, total = {}, 0.0
    for _ in range(5):
        pick = None
        for cost, at, v in cands:
            if at in changes:
                continue
            q = list(r)
            q[at] = v
            s = score(q)
            key = (s, cost)
            if pick is None or key < pick[0]:
                pick = (key, at, v, cost)
        if not pick:
            break
        _, at, v, cost = pick
        r[at] = v
        changes[at] = v
        total += cost
        if score(r) < 0.5:
            break
    return {header[a]: v for a, v in changes.items()}, total, "greedy"


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    ri = int(picks[0])
    changes, cost, how = explain(header, rows, ri)
    if not changes:
        print("Row %d: %s; no change needed." % (ri, how))
    else:
        print("Row %d: smallest change to un-flag it (%s search):" % (ri, how))
        for k, v in changes.items():
            print("  set %s: %s -> %s" % (k, rows[ri][header.index(k)], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
