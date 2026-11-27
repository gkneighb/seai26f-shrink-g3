import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def gini(p, n):
    if n == 0:
        return 0.0
    q = p / n
    return 2 * q * (1 - q)


def build(X, y, idx, feats, depth, uniq):
    n = len(idx)
    p = sum(y[i] for i in idx)
    node = {"n": n, "p": p}
    if depth >= 8 or n < 10 or p == 0 or p == n:
        return node
    base = gini(p, n)
    best = None
    for f in feats:
        vals = sorted((X[i][f], y[i]) for i in idx)
        lp = 0
        for k in range(n - 1):
            lp += vals[k][1]
            if vals[k][0] == vals[k + 1][0]:
                continue
            nl = k + 1
            nr = n - nl
            if nl < 5 or nr < 5:
                continue
            score = (nl * gini(lp, nl) + nr * gini(p - lp, nr)) / n
            if best is None or score < best[0]:
                best = (score, f, (vals[k][0] + vals[k + 1][0]) / 2)
    if best is None or best[0] >= base - 1e-9:
        return node
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    node["f"] = f
    node["t"] = t
    node["l"] = build(X, y, L, feats, depth + 1, uniq)
    node["r"] = build(X, y, R, feats, depth + 1, uniq)
    return node


def leaves(node, cons, out):
    if "f" not in node:
        out.append((cons, node))
        return
    f, t = node["f"], node["t"]
    lo, hi = cons.get(f, (float("-inf"), float("inf")))
    c1 = dict(cons)
    c1[f] = (lo, min(hi, t))
    leaves(node["l"], c1, out)
    c2 = dict(cons)
    c2[f] = (max(lo, t), hi)
    leaves(node["r"], c2, out)


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def main():
    path = sys.argv[1]
    rown = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goals = [c for c in header if c.endswith("+") or c.endswith("-")]
    gi = [header.index(c) for c in goals]
    inputs = [j for j, c in enumerate(header)
              if j not in gi and not c.endswith("X") and c[:1].isupper()]
    # medians for missing
    med = {}
    for j in inputs:
        v = sorted(x for x in (num(r[j]) for r in rows) if x is not None)
        med[j] = v[len(v) // 2] if v else 0.0
    X = []
    for r in rows:
        X.append({j: (num(r[j]) if num(r[j]) is not None else med[j]) for j in inputs})
    y = []
    for r in rows:
        fl = 0
        for j in gi:
            v = num(r[j])
            if v is not None and v > 0:
                fl = 1
        y.append(fl)
    uniq = {j: sorted(set(x[j] for x in X)) for j in inputs}
    std = {}
    for j in inputs:
        u = uniq[j]
        std[j] = (u[-1] - u[0]) or 1.0
    if rown < 0 or rown >= len(rows):
        print("row out of range")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    cur = X[rown]
    print("Row %d: %s" % (rown, ", ".join("%s=%s" % (goals[k], rows[rown][gi[k]]) for k in range(len(gi)))))
    if not y[rown]:
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    tree = build(X, y, list(range(len(rows))), inputs, 0, uniq)
    lv = []
    leaves(tree, {}, lv)
    cands = []
    for cons, nd in lv:
        frac = nd["p"] / nd["n"] if nd["n"] else 1
        if frac > 0.1 or nd["n"] < 3:
            continue
        ch = {}
        cost = 0.0
        for f, (lo, hi) in cons.items():
            v = cur[f]
            if v > hi:
                new = max(u for u in uniq[f] if u <= hi)
            elif v <= lo:
                new = min(u for u in uniq[f] if u > lo)
            else:
                continue
            ch[f] = new
            cost += abs(new - v) / std[f]
        cands.append((len(ch), cost, frac, ch))
    if not cands:
        print("No confident un-flagged region found; no change recommended.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    ch = cands[0][3]
    print("Smallest change found (learned from the other methods in the data) to un-flag it:")
    out = {}
    for f, new in ch.items():
        print("  %s: %s -> %s" % (header[f], fmt(cur[f]), fmt(new)))
        out[header[f]] = fmt(new)
    if not ch:
        print("  (none needed by model)")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
