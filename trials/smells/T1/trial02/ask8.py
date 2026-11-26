import sys
import csv
import json
import math

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def gini(p, n):
    if n == 0:
        return 0.0
    q = p / n
    return 2 * q * (1 - q)


def build(X, y, idx, feats, depth, min_leaf=5, max_depth=6):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    if depth >= max_depth or pos == 0 or pos == n or n < 2 * min_leaf:
        return {"leaf": True, "p": pos / n if n else 0.0, "n": n}
    best = None
    base = gini(pos, n) * n
    for f in feats:
        order = sorted(idx, key=lambda i: X[i][f])
        lp = 0
        for k in range(1, n):
            lp += y[order[k - 1]]
            a = X[order[k - 1]][f]
            b = X[order[k]][f]
            if a == b or k < min_leaf or n - k < min_leaf:
                continue
            score = gini(lp, k) * k + gini(pos - lp, n - k) * (n - k)
            if best is None or score < best[0]:
                best = (score, f, (a + b) / 2.0)
    if best is None or best[0] >= base - 1e-12:
        return {"leaf": True, "p": pos / n, "n": n}
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    return {"leaf": False, "f": f, "t": t,
            "l": build(X, y, L, feats, depth + 1, min_leaf, max_depth),
            "r": build(X, y, R, feats, depth + 1, min_leaf, max_depth)}


def leaves(node, cons):
    if node["leaf"]:
        yield node, cons
        return
    f, t = node["f"], node["t"]
    yield from leaves(node["l"], cons + [(f, "<=", t)])
    yield from leaves(node["r"], cons + [(f, ">", t)])


def predict(node, x):
    while not node["leaf"]:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["p"]


def main():
    path = sys.argv[1]
    rown = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    inputs = [j for j, h in enumerate(header)
              if h not in GOALS and not h.endswith("X")]
    gi = [header.index(g) for g in GOALS if g in header]

    # column medians for missing values
    med = {}
    for j in inputs:
        vals = sorted(v for v in (num(r[j]) for r in rows if j < len(r)) if v is not None)
        med[j] = vals[len(vals) // 2] if vals else 0.0
    X, y, rowvec = [], [], []
    for r in rows:
        v = []
        for j in inputs:
            val = num(r[j]) if j < len(r) else None
            v.append(med[j] if val is None else val)
        rowvec.append(v)
    for k, r in enumerate(rows):
        gs = [num(r[j]) for j in gi]
        if any(g is None for g in gs):
            continue
        X.append(rowvec[k])
        y.append(1 if any(g >= 1 for g in gs) else 0)
    if not X:
        print("No usable data.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    target = rowvec[rown]
    raw = rows[rown]
    cur = [num(raw[j]) for j in gi]
    print("Row %d goals: %s" % (rown, dict(zip(GOALS, cur))))

    feats = list(range(len(inputs)))
    tree = build(X, y, list(range(len(X))), feats, 0)

    obs = [sorted(set(x[f] for x in X)) for f in feats]
    sd = []
    for f in feats:
        m = sum(x[f] for x in X) / len(X)
        s = math.sqrt(sum((x[f] - m) ** 2 for x in X) / len(X))
        sd.append(s if s > 0 else 1.0)

    if predict(tree, target) < 0.2 and all((c or 0) == 0 for c in cur):
        print("Row is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    best = None
    for leaf, cons in leaves(tree, []):
        if leaf["p"] >= 0.2 or leaf["n"] < 5:
            continue
        lo, hi = {}, {}
        for f, op, t in cons:
            if op == "<=":
                hi[f] = min(hi.get(f, float("inf")), t)
            else:
                lo[f] = max(lo.get(f, float("-inf")), t)
        changes = {}
        ok = True
        cost = 0.0
        for f in set(lo) | set(hi):
            l = lo.get(f, float("-inf"))
            h = hi.get(f, float("inf"))
            v = target[f]
            if l < v <= h:
                continue
            cands = [o for o in obs[f] if l < o <= h]
            if not cands:
                ok = False
                break
            nv = min(cands, key=lambda o: abs(o - v))
            changes[f] = nv
            cost += 1 + abs(nv - v) / sd[f] * 0.1
        if not ok:
            continue
        key = (cost, leaf["p"])
        if best is None or key < best[0]:
            best = (key, changes)

    out = {}
    if best is None:
        print("No small change found from the data.")
    else:
        for f, nv in sorted(best[1].items()):
            name = header[inputs[f]]
            nv = int(nv) if float(nv).is_integer() else nv
            old = target[f]
            old = int(old) if float(old).is_integer() else old
            out[name] = nv
            print("Change %s: %s -> %s" % (name, old, nv))
        print("Predicted to un-flag both Is_LM+ and Is_FE+ (model estimate from similar methods).")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
