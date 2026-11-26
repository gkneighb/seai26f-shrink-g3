import sys, json
from ezr import csv
from ask2 import roles, isnum, build, make_dist


def predict_risk(dist, known, row, ri, k=5):
    near = sorted(known, key=lambda z: dist(row, z))[:k]
    ws = [1.0 / (dist(row, z) + 1e-3) for z in near]
    return sum(w * z[ri] for w, z in zip(ws, near)) / sum(ws)


def analyse(path, target):
    names, rows = build(path)
    xs, ys = roles(names)
    ri = names.index("RISKS-")
    vals = sorted((r[ri] for r in rows if isnum(r[ri])), reverse=True)
    nq = max(1, len(vals) // 4)
    cutoff = vals[nq - 1]
    row = rows[target]
    dist = make_dist(names, xs, rows)
    known = [r for i, r in enumerate(rows) if i != target and isnum(r[ri])]
    base = predict_risk(dist, known, row, ri)
    inputs = [a for a in xs if names[a] not in ("DATA", "KLOC")]
    span = {}
    cands = {}
    for a in inputs:
        vs = sorted({r[a] for r in rows if r[a] != "?"}, key=lambda v: (str(type(v)), v))
        cands[a] = vs
        nums = [v for v in vs if isnum(v)]
        span[a] = (max(nums) - min(nums)) or 1 if nums and names[a][:1].isupper() else None

    def cost(a, v):
        if span[a] is None or not isnum(v) or not isnum(row[a]):
            return 1.0
        return abs(v - row[a]) / span[a]

    def trial(ch):
        r = list(row)
        for a, v in ch.items():
            r[a] = v
        return predict_risk(dist, known, r, ri)

    singles = []
    for a in inputs:
        for v in cands[a]:
            if v == row[a]:
                continue
            p = trial({a: v})
            singles.append((p, cost(a, v), a, v))
    ok = [s for s in singles if s[0] < cutoff]
    if ok:
        p, c, a, v = min(ok, key=lambda s: (s[1], s[0]))
        return {names[a]: v}, p, base, cutoff, True
    # pairs among the most promising single changes
    best_per = {}
    for p, c, a, v in sorted(singles):
        best_per.setdefault(a, []).append((p, c, a, v))
    pool = []
    for a, l in best_per.items():
        pool.extend(l[:3])
    pool = sorted(pool)[:30]
    pairs = []
    for i, s in enumerate(pool):
        for t in pool[i + 1:]:
            if s[2] == t[2]:
                continue
            p = trial({s[2]: s[3], t[2]: t[3]})
            if p < cutoff:
                pairs.append((s[1] + t[1], p, s, t))
    if pairs:
        c, p, s, t = min(pairs, key=lambda z: (z[0], z[1]))
        return {names[s[2]]: s[3], names[t[2]]: t[3]}, p, base, cutoff, True
    if singles:
        p, c, a, v = min(singles)
        return {names[a]: v}, p, base, cutoff, False
    return {}, base, base, cutoff, False


def main(path, picks=None):
    target = int(picks[0])
    ch, p, base, cutoff, ok = analyse(path, target)
    print("Riskiest quarter starts at RISKS- >= %.3f; row %d is estimated at %.3f." % (cutoff, target, base))
    if ch:
        print("Smallest change found: %s" % ", ".join("%s -> %s" % kv for kv in ch.items()))
        print("Estimated RISKS- after change: %.3f (%s)" % (
            p, "out of the riskiest quarter" if ok else "best found, may not be enough"))
    else:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
