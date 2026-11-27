import sys, itertools
from ezr import Tbl, csv, Num


def predict(t, pool, row, k=5):
    ds = sorted(((t.distx(row, r), r[ri_at(t)]) for r in pool),
                key=lambda p: p[0])[:k]
    return sum(d[1] for d in ds) / len(ds)


def ri_at(t):
    for c in t.cols.all:
        if c.name == "RISKS-":
            return c.at


def candidates(t, c, rows, cur, m=5):
    vals = sorted({r[c.at] for r in rows if r[c.at] != "?"}, key=str)
    if isinstance(c, Num) and len(vals) > m:
        vals = [vals[int(i * (len(vals) - 1) / (m - 1))] for i in range(m)]
    return [v for v in vals if v != cur]


def delta(c, a, b):
    if a == "?":
        return 1
    return c.dist(a, b)


def main(argv):
    t = Tbl(csv(argv[1]))
    idx = int(argv[2]) if len(argv) > 2 else 0
    row = t.rows[idx]
    rat = ri_at(t)
    risks = sorted(r[rat] for r in t.rows)
    cut = risks[min(len(risks) - 1, int(0.75 * len(risks)))]
    print("riskiest quarter: RISKS- >= %s; row %d has %s" % (cut, idx, row[rat]))
    if row[rat] < cut:
        print("row is not in the riskiest quarter; no change needed")
        print("RESULT " + __import__("json").dumps({"changes": {}}))
        return
    others = [r for r in t.rows if r is not row]
    step = max(1, len(others) // 400)
    pool = others[::step]
    base = predict(t, pool, row)
    print("baseline predicted risk %.3f" % base)
    xs = [c for c in t.cols.x if c.at != rat]
    cand = {c.at: candidates(t, c, t.rows, row[c.at]) for c in xs}

    def trial(changes):
        r = list(row)
        for at, v in changes:
            r[at] = v
        return predict(t, pool, r)

    singles = []
    for c in xs:
        for v in cand[c.at]:
            p = trial([(c.at, v)])
            singles.append((p, c, v))
    best = None  # (n, delta, pred, changes)

    def consider(changes, p):
        nonlocal best
        d = sum(delta(t.cols.all[a], row[a], v) for a, v in changes)
        key = (len(changes), d, p)
        if p < cut and (best is None or key < best[0]):
            best = (key, changes)

    for p, c, v in singles:
        consider([(c.at, v)], p)
    if best is None:
        top, seen = [], set()
        for p, c, v in sorted(singles, key=lambda s: s[0]):
            if c.at not in seen:
                seen.add(c.at); top.append(c)
            if len(top) == 6:
                break
        for a, b in itertools.combinations(top, 2):
            for va in cand[a.at]:
                for vb in cand[b.at]:
                    ch = [(a.at, va), (b.at, vb)]
                    consider(ch, trial(ch))
    if best is None:
        # greedy fallback
        ch, cur = [], base
        used = set()
        for _ in range(5):
            opts = []
            for c in xs:
                if c.at in used:
                    continue
                for v in cand[c.at]:
                    opts.append((trial(ch + [(c.at, v)]), c.at, v))
            if not opts:
                break
            p, at, v = min(opts)
            if p >= cur:
                break
            ch.append((at, v)); used.add(at); cur = p
            if p < cut:
                break
        best = ((len(ch), 0, cur), ch)
    changes = {t.cols.all[a].name: v for a, v in best[1]}
    print("recommended change (predicted risk %.3f, cutoff %s):" % (best[0][2], cut))
    for a, v in best[1]:
        print("  %s: %s -> %s" % (t.cols.all[a].name, row[a], v))
    print("RESULT " + __import__("json").dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv)
