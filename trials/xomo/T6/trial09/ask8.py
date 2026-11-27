import sys, json
from itertools import combinations
from ezr import Tbl, csv, Num


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def predict(t, row, train, k=5):
    ds = sorted((t.distx(row, r), j) for j, r in enumerate(train))[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in ds]
    return sum(w * train[j][RI] for w, (_, j) in zip(ws, ds)) / sum(ws)


def cands(c, rows, k=12):
    vals = sorted(set(r[c.at] for r in rows if r[c.at] != "?"), key=str)
    if isinstance(c, Num) and len(vals) > k:
        vals = sorted({vals[int(i * (len(vals) - 1) / (k - 1))]
                       for i in range(k)})
    return vals


RI = 0


def main(path, args):
    global RI
    t = Tbl(csv(path))
    rows = t.rows
    RI = t.cols.names.index("RISKS-")
    target = int(args[0])
    row = rows[target]
    rk = sorted(r[RI] for r in rows if num(r[RI]))
    thr = rk[int(0.75 * (len(rk) - 1))]
    train = [r for i, r in enumerate(rows) if i != target and num(r[RI])]
    base = predict(t, row, train)
    cur = row[RI]
    print("Riskiest-quarter threshold: RISKS- >= %s" % thr)
    print("Row %d: RISKS- = %s, model estimate %.4f" % (target, cur, base))
    goal = min(thr, base) if base >= thr else base
    # need predicted risk below threshold and below base
    singles = []
    cols = [c for c in t.cols.x if c.name != "coin"]
    for c in cols:
        for v in cands(c, rows):
            if v == row[c.at]:
                continue
            nr = list(row)
            nr[c.at] = v
            p = predict(t, nr, train)
            singles.append((c.dist(row[c.at], v), p, c, v))
    ok = [s for s in singles if s[1] < thr and s[1] < base]
    changes = {}
    if ok:
        ok.sort(key=lambda s: (s[0], s[1]))
        d, p, c, v = ok[0]
        changes = {c.name: v}
        print("Smallest single change: %s %s -> %s (estimated risk %.4f)"
              % (c.name, row[c.at], v, p))
    else:
        top = sorted(singles, key=lambda s: s[1])
        seen, pool = set(), []
        for s in top:
            if s[2].name not in seen:
                seen.add(s[2].name)
                pool.append(s)
            if len(pool) >= 8:
                break
        best = None
        for a, b in combinations(pool, 2):
            nr = list(row)
            nr[a[2].at] = a[3]
            nr[b[2].at] = b[3]
            p = predict(t, nr, train)
            cost = a[0] + b[0]
            if p < thr and (best is None or cost < best[0]):
                best = (cost, p, a, b)
        if best:
            cost, p, a, b = best
            changes = {a[2].name: a[3], b[2].name: b[3]}
            print("Smallest combined change (estimated risk %.4f):" % p)
        elif top:
            s = top[0]
            changes = {s[2].name: s[3]}
            print("No change clearly escapes; best single move reduces estimate to %.4f"
                  % s[1])
        for k_, v_ in changes.items():
            print("  %s: %s -> %s" % (k_, row[t.cols.names.index(k_)], v_))
    if not changes:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
