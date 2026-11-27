import csv
import json
import sys
import itertools


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def gini(p, n):
    return 0 if n == 0 else 2 * (p / n) * (1 - p / n)


def build_tree(X, y, idx, cols, depth, cand, min_leaf=5, max_depth=6):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    if depth >= max_depth or pos == 0 or pos == n or n < 2 * min_leaf:
        return pos / n if n else 0.0
    best = None
    base = gini(pos, n) * n
    for c in cols:
        vals = sorted(idx, key=lambda i: X[i][c])
        lp = 0
        total = n
        step = max(1, n // 60)
        for k in range(1, n):
            lp += y[vals[k - 1]]
            if k % step and X[vals[k]][c] == X[vals[k - 1]][c]:
                continue
            if X[vals[k]][c] == X[vals[k - 1]][c]:
                continue
            if k < min_leaf or n - k < min_leaf:
                continue
            sc = gini(lp, k) * k + gini(pos - lp, n - k) * (n - k)
            if best is None or sc < best[0]:
                best = (sc, c, (X[vals[k]][c] + X[vals[k - 1]][c]) / 2)
    if best is None or best[0] >= base - 1e-9:
        return pos / n
    _, c, thr = best
    L = [i for i in idx if X[i][c] <= thr]
    R = [i for i in idx if X[i][c] > thr]
    return (c, thr,
            build_tree(X, y, L, cols, depth + 1, cand),
            build_tree(X, y, R, cols, depth + 1, cand))


def predict(t, x):
    while isinstance(t, tuple):
        t = t[2] if x[t[0]] <= t[1] else t[3]
    return t


def thresholds(t, out):
    if isinstance(t, tuple):
        out.setdefault(t[0], set()).add(t[1])
        thresholds(t[2], out)
        thresholds(t[3], out)


def main():
    path = sys.argv[1]
    qrow = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    inputs = [i for i, h in enumerate(header)
              if i not in goals and i not in ignore and h[:1].isupper()]
    # medians
    med = {}
    for c in inputs:
        v = sorted(x for x in (to_num(r[c]) for r in rows if c < len(r)) if x is not None)
        med[c] = v[len(v) // 2] if v else 0.0
    X = []
    for r in rows:
        X.append({c: (to_num(r[c]) if c < len(r) and to_num(r[c]) is not None else med[c]) for c in inputs})
    gcols = [g for g in goals if header[g].endswith("+") and header[g] in ("Is_LM+", "Is_FE+")]
    if not gcols:
        gcols = goals
    Y = {}
    for g in gcols:
        Y[g] = [1 if (to_num(r[g]) or 0) > 0.5 else 0 for r in rows]
    idx = list(range(len(rows)))
    trees = {g: build_tree(X, Y[g], idx, inputs, 0, None) for g in gcols}

    x0 = dict(X[qrow])
    print("Row %d current labels: %s" % (qrow, {header[g]: Y[g][qrow] for g in gcols}))
    print("Model-predicted flag probability: %s" %
          {header[g]: round(predict(trees[g], x0), 2) for g in gcols})

    def ok(x):
        return all(predict(trees[g], x) < 0.5 for g in gcols)

    if ok(x0):
        print("Model already predicts un-flagged; no change needed from the model's view.")
        if all(Y[g][qrow] == 0 for g in gcols):
            print("RESULT " + json.dumps({"changes": {}}))
            return

    th = {}
    for g in gcols:
        thresholds(trees[g], th)
    used = sorted(th)
    std = {}
    for c in inputs:
        vs = [x[c] for x in X]
        m = sum(vs) / len(vs)
        s = (sum((v - m) ** 2 for v in vs) / len(vs)) ** 0.5
        std[c] = s or 1.0
    cands = {}
    for c in used:
        vals = sorted(set(x[c] for x in X))
        cs = set()
        for t in th[c]:
            lo = [v for v in vals if v <= t]
            hi = [v for v in vals if v > t]
            if lo:
                cs.add(lo[-1])
            if hi:
                cs.add(hi[0])
            cs.add(t)
        cs.discard(x0[c])
        cands[c] = sorted(cs)

    def cost(ch):
        return sum(abs(v - x0[c]) / std[c] for c, v in ch.items())

    best = None
    for k in (1, 2, 3):
        if k == 3 and len(used) > 12:
            break
        for combo in itertools.combinations(used, k):
            for vals in itertools.product(*[cands[c] for c in combo]):
                x = dict(x0)
                for c, v in zip(combo, vals):
                    x[c] = v
                if ok(x):
                    ch = dict(zip(combo, vals))
                    cc = cost(ch)
                    if best is None or cc < best[0]:
                        best = (cc, ch)
        if best:
            break

    if not best:
        print("No small change found that un-flags this method.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    out = {}
    for c, v in best[1].items():
        if abs(v - round(v)) > 1e-9:
            v = round(v, 3)
        else:
            v = int(round(v))
        out[header[c]] = v
        print("Change %s: %s -> %s" % (header[c], x0[c], v))
    print("These %d change(s) are predicted to set both Is_LM+ and Is_FE+ to 0." % len(out))
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
