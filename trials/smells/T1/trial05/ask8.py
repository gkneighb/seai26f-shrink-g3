import csv, sys, json, bisect

def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows

def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None

def gini(p, n):
    if n == 0:
        return 0.0
    q = p / n
    return 2 * q * (1 - q)

def build(X, y, idx, depth, nf, maxd=7, minleaf=4):
    n = len(idx)
    p = sum(y[i] for i in idx)
    node = {"n": n, "p": p}
    if depth >= maxd or p == 0 or p == n or n < 2 * minleaf:
        return node
    base = gini(p, n)
    best = None
    for f in range(nf):
        pr = sorted((X[i][f], y[i]) for i in idx)
        lp = 0
        for k in range(1, n):
            lp += pr[k - 1][1]
            if pr[k][0] == pr[k - 1][0]:
                continue
            if k < minleaf or n - k < minleaf:
                continue
            sc = (k * gini(lp, k) + (n - k) * gini(p - lp, n - k)) / n
            if best is None or sc < best[0]:
                best = (sc, f, (pr[k][0] + pr[k - 1][0]) / 2)
    if best is None or best[0] >= base - 1e-9:
        return node
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    node.update(f=f, t=t, l=build(X, y, L, depth + 1, nf, maxd, minleaf),
                r=build(X, y, R, depth + 1, nf, maxd, minleaf))
    return node

def leaves(node, bounds, out):
    if "f" not in node:
        out.append((dict(bounds), node))
        return
    f, t = node["f"], node["t"]
    lo, hi = bounds.get(f, (float("-inf"), float("inf")))
    bounds[f] = (lo, min(hi, t))
    leaves(node["l"], bounds, out)
    bounds[f] = (max(lo, t), hi)
    leaves(node["r"], bounds, out)
    if (lo, hi) == (float("-inf"), float("inf")):
        del bounds[f]
    else:
        bounds[f] = (lo, hi)

def predict(node, x):
    while "f" in node:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["p"] / node["n"] if node["n"] else 0

def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)

def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    inputs = [i for i, h in enumerate(header)
              if i not in goals and not h.endswith("X")]
    names = [header[i] for i in inputs]
    nf = len(inputs)
    raw = [[num(r[i]) if i < len(r) else None for i in inputs] for r in rows]
    med = []
    for f in range(nf):
        v = sorted(r[f] for r in raw if r[f] is not None)
        med.append(v[len(v) // 2] if v else 0.0)
    X = [[(r[f] if r[f] is not None else med[f]) for f in range(nf)] for r in raw]
    gcols = [i for i in goals if header[i] in ("Is_LM+", "Is_FE+")]
    y = []
    for r in rows:
        y.append(1 if any(i < len(r) and num(r[i]) == 1 for i in gcols) else 0)
    x = X[row]
    print(f"Row {row}: flagged = {bool(y[row])}")
    if not y[row]:
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    tree = build(X, y, list(range(len(X))), 0, nf)
    obs = [sorted(set(r[f] for r in X)) for f in range(nf)]
    sd = []
    for f in range(nf):
        m = sum(r[f] for r in X) / len(X)
        s = (sum((r[f] - m) ** 2 for r in X) / len(X)) ** 0.5
        sd.append(s or 1.0)
    lv = []
    leaves(tree, {}, lv)
    cands = []
    for b, node in lv:
        if node["n"] == 0:
            continue
        rate = node["p"] / node["n"]
        if rate >= 0.5:
            continue
        ch = {}
        for f, (lo, hi) in b.items():
            v = x[f]
            if lo < v <= hi:
                continue
            if v <= lo:
                k = bisect.bisect_right(obs[f], lo)
                if k >= len(obs[f]):
                    break
                ch[f] = obs[f][k]
            else:
                k = bisect.bisect_right(obs[f], hi) - 1
                if k < 0:
                    break
                ch[f] = obs[f][k]
        else:
            cost = sum(abs(nv - x[f]) / sd[f] for f, nv in ch.items())
            cands.append((len(ch), round(rate, 3) > 0.15, cost, rate, ch))
    cands.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
    changes = {}
    if cands:
        ch = cands[0][4]
        x2 = list(x)
        for f, v in ch.items():
            x2[f] = v
        print(f"Model-predicted flag risk before: {predict(tree, x):.2f}, after: {predict(tree, x2):.2f}")
        for f, v in ch.items():
            print(f"Change {names[f]}: {fmt(x[f])} -> {fmt(v)}")
            changes[names[f]] = fmt(v)
        if not ch:
            print("Model already predicts unflagged; no change found.")
    else:
        print("No un-flagging change found.")
    print("RESULT " + json.dumps({"changes": changes}))

if __name__ == "__main__":
    main()
