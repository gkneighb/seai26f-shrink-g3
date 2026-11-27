import sys, json
from ezr import Tbl, csv
from ask4 import predict, isnum


def cost(old, new, span):
    if isnum(old) and isnum(new):
        return abs(new - old) / (span or 1)
    return 1.0


def main(path, picks=None):
    t = Tbl(csv(path))
    names = t.cols.names
    gi = t.cols.y[0].at
    xs = [c.at for c in t.cols.x]
    rows = t.rows
    ti = int(picks[0])
    target = rows[ti]
    known = sorted(r[gi] for r in rows if isnum(r[gi]))
    med = known[len(known) // 2]
    print("Row %d bill %s, median bill %s" % (ti, target[gi], med))
    if isnum(target[gi]) and target[gi] <= med:
        print("This config is already at or under the median; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    train = [r for i, r in enumerate(rows) if i != ti and isnum(r[gi])]
    spans = {}
    cands = {}
    for c in xs:
        vals = sorted(set(r[c] for r in rows if r[c] != "?"))
        nums = [v for v in vals if isnum(v)]
        spans[c] = (max(nums) - min(nums)) if nums else 1
        cur = target[c]
        others = [v for v in vals if v != cur]
        others.sort(key=lambda v: cost(cur, v, spans[c]))
        cands[c] = others[:8]

    def pred(changes):
        r = list(target)
        for c, v in changes.items():
            r[c] = v
        return predict(train, r, xs, gi)

    options = []
    for c in xs:
        for v in cands[c]:
            options.append((cost(target[c], v, spans[c]), {c: v}))
    best = None
    for sz, ch in sorted(options, key=lambda p: p[0]):
        p = pred(ch)
        if p < med:
            best = (sz, ch, p)
            break
    if best is None:
        pairs = []
        for a in range(len(xs)):
            for b in range(a + 1, len(xs)):
                ca, cb = xs[a], xs[b]
                for va in cands[ca][:5]:
                    for vb in cands[cb][:5]:
                        sz = cost(target[ca], va, spans[ca]) + cost(target[cb], vb, spans[cb])
                        pairs.append((sz, {ca: va, cb: vb}))
        for sz, ch in sorted(pairs, key=lambda p: p[0]):
            p = pred(ch)
            if p < med:
                best = (sz, ch, p)
                break
    if best is None:
        scored = [(pred(ch), sz, ch) for sz, ch in options]
        p, sz, ch = min(scored, key=lambda s: s[0])
        best = (sz, ch, p)
        print("No small change is predicted to get under the median; best single change shown.")
    sz, ch, p = best
    changes = {names[c]: v for c, v in ch.items()}
    print("Smallest recommended change (predicted bill %.4g vs median %.4g):" % (p, med))
    for c, v in ch.items():
        print("  %s: %s -> %s" % (names[c], target[c], v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
