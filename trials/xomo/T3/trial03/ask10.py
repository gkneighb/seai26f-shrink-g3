import sys, csv, json, random, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    info = []
    for i, h in enumerate(header):
        ignore = h.endswith("X")
        goal = h.endswith("-") or h.endswith("+")
        num = h[0].isupper()
        info.append((i, h, ignore, goal, num))
    return info


def tofloat(s):
    try:
        return float(s)
    except Exception:
        return None


def prepare(header, rows):
    info = roles(header)
    goals = [(i, h) for i, h, ig, g, n in info if g and not ig]
    feats = [(i, n) for i, h, ig, g, n in info if not g and not ig]
    gvals = []
    for r in rows:
        gv = []
        for i, h in goals:
            v = tofloat(r[i]) if i < len(r) else None
            if v is not None and h.endswith("+"):
                v = -v  # internally minimise
            gv.append(v)
        gvals.append(gv)
    # features
    cats = {}
    fv = []
    for r in rows:
        x = []
        for i, n in feats:
            s = r[i] if i < len(r) else "?"
            if n:
                v = tofloat(s)
                x.append(v)
            else:
                d = cats.setdefault(i, {})
                x.append(float(d.setdefault(s, len(d))) if s != "?" else None)
        fv.append(x)
    nf = len(feats)
    lo, hi = [], []
    for j in range(nf):
        col = [x[j] for x in fv if x[j] is not None]
        lo.append(min(col) if col else 0.0)
        hi.append(max(col) if col else 1.0)
    X = []
    for x in fv:
        X.append([0.5 if x[j] is None else (x[j] - lo[j]) / ((hi[j] - lo[j]) or 1.0)
                  for j in range(nf)])
    return goals, gvals, X


def scores(gvals):
    ng = len(gvals[0]) if gvals else 0
    lo, hi = [], []
    for j in range(ng):
        col = [g[j] for g in gvals if g[j] is not None]
        lo.append(min(col)); hi.append(max(col))
    out = []
    for g in gvals:
        if any(v is None for v in g):
            out.append(None)
            continue
        s = 0.0
        for j, v in enumerate(g):
            s += ((v - lo[j]) / ((hi[j] - lo[j]) or 1.0)) ** 2
        out.append(math.sqrt(s / ng))
    return out


def dist(a, b):
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def picker(X, sc, valid, budget=12, seed=1):
    rnd = random.Random(seed)
    first = rnd.choice(valid)
    seen = [first]
    while len(seen) < 8 and len(seen) < len(valid):
        best, bd = None, -1
        for i in valid:
            if i in seen:
                continue
            d = min(dist(X[i], X[k]) for k in seen)
            if d > bd:
                best, bd = i, d
        seen.append(best)
    leader = min(seen, key=lambda i: sc[i])
    near = sorted((i for i in valid if i not in seen), key=lambda i: dist(X[i], X[leader]))
    for i in near[:budget - len(seen)]:
        seen.append(i)
    pick = min(seen, key=lambda i: sc[i])
    return pick, seen


def rank_of(value, allv, tol=0.01):
    return sum(1 for v in set(round(a, 6) for a in allv) if v < value - tol and True) if False else \
        len(set(round(a, 2) for a in allv if a < value - tol))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals, gvals, X = prepare(header, rows)
    sc = scores(gvals)
    valid = [i for i, s in enumerate(sc) if s is not None]
    if not valid:
        print("no usable rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}))
        return
    pick, seen = picker(X, sc, valid)
    rnd = random.Random(7)
    rsample = rnd.sample(valid, min(12, len(valid)))
    rbest = min(rsample, key=lambda i: sc[i])
    best = min(valid, key=lambda i: sc[i])

    vals = {"picker": sc[pick], "random": sc[rbest], "best": sc[best]}
    allv = list(vals.values())
    ranks = {k: len([a for a in set(round(x, 6) for x in allv) if a < v - 0.01])
             for k, v in vals.items()}
    # dense ranks among the three
    uniq = []
    for v in sorted(vals.values()):
        if not uniq or v - uniq[-1] > 0.01:
            uniq.append(v)
    ranks = {}
    for k, v in vals.items():
        ranks[k] = next(i for i, u in enumerate(uniq) if v - u <= 0.01 and v >= u - 1e-12)

    names = [h for _, h in goals]
    print("Score = normalised distance to ideal over goals %s (0 best, 1 worst)" % names)
    print("Rows usable: %d" % len(valid))
    print("Picker looked at %d rows, chose row %d, score %.3f" % (len(seen), pick, sc[pick]))
    print("Random 12 rows, best of them row %d, score %.3f" % (rbest, sc[rbest]))
    print("True best row %d, score %.3f" % (best, sc[best]))
    for extra in sys.argv[2:]:
        try:
            k = int(extra)
            print("Row %d score: %s" % (k, "n/a" if sc[k] is None else "%.3f" % sc[k]))
        except Exception:
            pass
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
