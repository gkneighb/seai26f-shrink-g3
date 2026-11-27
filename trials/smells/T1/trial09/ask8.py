import sys
import csv
import json
import itertools

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def gini(p, n):
    if n == 0:
        return 0.0
    q = p / n
    return 2 * q * (1 - q)


def build(X, y, idx, depth, nf):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    if depth >= 6 or n < 10 or pos == 0 or pos == n:
        return ("leaf", pos / n if n else 0.0)
    best = None
    base = gini(pos, n)
    for f in range(nf):
        order = sorted(idx, key=lambda i: X[i][f])
        lp = 0
        for k in range(n - 1):
            lp += y[order[k]]
            a, b = X[order[k]][f], X[order[k + 1]][f]
            if a == b:
                continue
            ln = k + 1
            rn = n - ln
            if ln < 3 or rn < 3:
                continue
            score = (ln * gini(lp, ln) + rn * gini(pos - lp, rn)) / n
            if best is None or score < best[0]:
                best = (score, f, (a + b) / 2.0)
    if best is None or best[0] >= base - 1e-9:
        return ("leaf", pos / n)
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    return ("split", f, t, build(X, y, L, depth + 1, nf), build(X, y, R, depth + 1, nf))


def predict(tree, x):
    while tree[0] == "split":
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return 1 if tree[1] >= 0.5 else 0


def thresholds(tree, acc):
    if tree[0] == "split":
        acc.setdefault(tree[1], set()).add(tree[2])
        thresholds(tree[3], acc)
        thresholds(tree[4], acc)


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def main():
    path = sys.argv[1]
    rown = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    gi = [header.index(g) for g in GOALS]
    inputs = [i for i, h in enumerate(header)
              if h not in GOALS and not h.endswith("X") and h[:1].isupper()]
    names = [header[i] for i in inputs]
    nf = len(inputs)

    cols = []
    for c in inputs:
        vals = sorted(v for v in (num(r[c]) for r in rows) if v is not None)
        med = vals[len(vals) // 2] if vals else 0.0
        cols.append(med)
    X = []
    for r in rows:
        x = []
        for k, c in enumerate(inputs):
            v = num(r[c]) if c < len(r) else None
            x.append(cols[k] if v is None else v)
        X.append(x)
    Y = []
    for g in gi:
        Y.append([1 if (num(r[g]) or 0) >= 0.5 else 0 for r in rows])

    cur = Y and [Y[k][rown] for k in range(len(gi))]
    print("Row %d current flags: %s" % (rown, dict(zip(GOALS, cur))))
    if not any(cur):
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    idx = list(range(len(rows)))
    trees = [build(X, Y[k], idx, 0, nf) for k in range(len(gi))]
    x0 = X[rown]

    def ok(x):
        return all(predict(t, x) == 0 for t in trees)

    th = {}
    for t in trees:
        thresholds(t, th)
    print("Model says currently unflagged: %s" % ok(x0))

    scale = []
    for k in range(nf):
        vs = [x[k] for x in X]
        m = sum(vs) / len(vs)
        sd = (sum((v - m) ** 2 for v in vs) / len(vs)) ** 0.5
        scale.append(sd if sd > 0 else 1.0)

    cands = {}
    for f, ts in th.items():
        vals = sorted(set(x[f] for x in X))
        cs = set()
        for t in ts:
            lo = [v for v in vals if v <= t]
            hi = [v for v in vals if v > t]
            if lo:
                cs.add(lo[-1])
            if hi:
                cs.add(hi[0])
        cs.discard(x0[f])
        cands[f] = sorted(cs)

    def cost(ch):
        return sum(abs(v - x0[f]) / scale[f] for f, v in ch.items())

    best = None
    feats = sorted(cands)
    for f in feats:
        for v in cands[f]:
            x = list(x0)
            x[f] = v
            if ok(x):
                c = cost({f: v})
                if best is None or c < best[0]:
                    best = (c, {f: v})
    if best is None:
        for f1, f2 in itertools.combinations(feats, 2):
            for v1 in cands[f1]:
                for v2 in cands[f2]:
                    x = list(x0)
                    x[f1] = v1
                    x[f2] = v2
                    if ok(x):
                        c = cost({f1: v1, f2: v2})
                        if best is None or c < best[0]:
                            best = (c, {f1: v1, f2: v2})
    if best is None:
        print("No small change found that un-flags this method under the learned model.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    changes = {}
    for f, v in best[1].items():
        changes[names[f]] = fmt(v)
        print("Change %s: %s -> %s" % (names[f], fmt(x0[f]), fmt(v)))
    print("Smallest change found (by decision-tree models of both smells) "
          "that would un-flag Is_LM+ and Is_FE+.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
