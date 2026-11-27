import sys, json
from itertools import combinations
from ezr import csv, Tbl
from ask2 import predict


def candidates(tbl, c, rows):
    vals = sorted({r[c.at] for r in rows if r[c.at] != "?"})
    if len(vals) > 12:
        vals = [vals[int(i * (len(vals) - 1) / 11)] for i in range(12)]
    return vals


def main(argv):
    tbl = Tbl(csv(argv[0]))
    t = int(argv[1])
    y = tbl.cols.y[0]
    row = tbl.rows[t]
    ys = sorted(r[y.at] for r in tbl.rows if r[y.at] != "?")
    med = ys[len(ys) // 2]
    train = [r for i, r in enumerate(tbl.rows) if i != t and r[y.at] != "?"]
    names = tbl.cols.names
    cur = row[y.at]
    print("Row %d bill %s vs typical (median) %s" % (t, cur, med))
    if cur != "?" and cur < med:
        print("Already under typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    xs = [c for c in tbl.cols.x]
    span = {}
    for c in xs:
        v = [r[c.at] for r in tbl.rows if isinstance(r[c.at], (int, float))]
        span[c.at] = (max(v) - min(v)) if v else 1
        if span[c.at] == 0:
            span[c.at] = 1
    cands = {c.at: candidates(tbl, c, tbl.rows) for c in xs}

    def size(at, v):
        o = row[at]
        if isinstance(v, (int, float)) and isinstance(o, (int, float)):
            return abs(v - o) / span[at]
        return 1.0

    def pred(ch):
        r = list(row)
        for at, v in ch.items():
            r[at] = v
        return predict(tbl, train, r)[y.name]

    best = None
    fallback = None
    for k in (1, 2):
        for combo in combinations(xs, k):
            lists = [[v for v in cands[c.at] if v != row[c.at]] for c in combo]
            def rec(i, ch):
                nonlocal best, fallback
                if i == len(combo):
                    p = pred(ch)
                    s = sum(size(a, v) for a, v in ch.items())
                    if p < med:
                        if best is None or s < best[0]:
                            best = (s, dict(ch), p)
                    if fallback is None or p < fallback[0]:
                        fallback = (p, dict(ch))
                    return
                for v in lists[i]:
                    ch[combo[i].at] = v
                    rec(i + 1, ch)
                    del ch[combo[i].at]
            rec(0, {})
        if best:
            break
    if best:
        s, ch, p = best
    else:
        p, ch = fallback if fallback else (cur, {})
    changes = {names[a]: v for a, v in ch.items()}
    if best:
        print("Smallest change predicted to get under typical (predicted bill %.4g):" % p)
    else:
        print("No small change reaches typical; best found (predicted bill %.4g):" % p)
    for a, v in ch.items():
        print("  %s: %s -> %s" % (names[a], row[a], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1:])
