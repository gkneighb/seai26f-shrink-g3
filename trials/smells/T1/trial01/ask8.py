import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return 0.0 if s.strip() == "?" else 0.0


def gini(p, n):
    if n == 0:
        return 0.0
    q = p / n
    return 2 * q * (1 - q)


def build(X, y, idx, feats, vals, depth, minleaf=5, maxdepth=6):
    n = len(idx)
    p = sum(y[i] for i in idx)
    node = {"n": n, "p": p}
    if depth >= maxdepth or p == 0 or p == n or n < 2 * minleaf:
        return node
    base = gini(p, n) * n
    best = None
    for f in feats:
        cands = vals[f]
        if len(cands) < 2:
            continue
        pairs = sorted((X[i][f], y[i]) for i in idx)
        total = len(pairs)
        cum = 0
        k = 0
        step_vals = set(cands)
        for j in range(total - 1):
            cum += pairs[j][1]
            if pairs[j][0] == pairs[j + 1][0]:
                continue
            nl = j + 1
            nr = total - nl
            if nl < minleaf or nr < minleaf:
                continue
            sc = gini(cum, nl) * nl + gini(p - cum, nr) * nr
            if best is None or sc < best[0]:
                best = (sc, f, (pairs[j][0] + pairs[j + 1][0]) / 2.0)
    if best is None or best[0] >= base - 1e-9:
        return node
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    node["f"] = f
    node["t"] = t
    node["l"] = build(X, y, L, feats, vals, depth + 1, minleaf, maxdepth)
    node["r"] = build(X, y, R, feats, vals, depth + 1, minleaf, maxdepth)
    return node


def leaves(node, path=()):
    if "f" not in node:
        yield node, path
        return
    yield from leaves(node["l"], path + ((node["f"], "<=", node["t"]),))
    yield from leaves(node["r"], path + ((node["f"], ">", node["t"]),))


def fmt(v):
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return round(v, 4)


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if not h.endswith("+") and not h.endswith("-") and not h.endswith("X")
             and h[:1].isupper()]
    X = [[num(c) if k < len(c_row) else 0.0 for k, c in enumerate(c_row)] for c_row in rows
         for _ in [0]] if False else None
    X = []
    for r in rows:
        r = r + ["0"] * (len(header) - len(r))
        X.append([num(c) for c in r])
    y = [1 if any(x[g] > 0.5 for g in goals) else 0 for x in X]
    vals = {f: sorted(set(x[f] for x in X)) for f in feats}
    sd = {}
    for f in feats:
        m = sum(x[f] for x in X) / len(X)
        s = math.sqrt(sum((x[f] - m) ** 2 for x in X) / len(X))
        sd[f] = s if s > 0 else 1.0

    t = X[row]
    print("Row %d: %s" % (row, ", ".join("%s=%s" % (header[g], fmt(t[g])) for g in goals)))
    if y[row] == 0:
        print("This method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    tree = build(X, y, list(range(len(X))), feats, vals, 0)
    best = None
    for leaf, p in leaves(tree):
        if leaf["p"] / leaf["n"] > 0.1:
            continue
        iv = {}
        for f, op, th in p:
            lo, hi = iv.get(f, (-math.inf, math.inf))
            if op == "<=":
                hi = min(hi, th)
            else:
                lo = max(lo, th)
            iv[f] = (lo, hi)
        ch = {}
        cost = 0.0
        ok = True
        for f, (lo, hi) in iv.items():
            v = t[f]
            if lo < v <= hi:
                continue
            if v <= lo:
                c = [u for u in vals[f] if lo < u <= hi]
                nv = c[0] if c else (lo + 1 if hi == math.inf else None)
            else:
                c = [u for u in vals[f] if lo < u <= hi]
                nv = c[-1] if c else (hi if lo == -math.inf else None)
            if nv is None:
                ok = False
                break
            ch[f] = nv
            cost += abs(nv - v) / sd[f]
        if not ok:
            continue
        key = (len(ch), cost)
        if best is None or key < best[0]:
            best = (key, ch, leaf)

    if best is None:
        # fallback: nearest unflagged row
        cands = [i for i in range(len(X)) if y[i] == 0]
        if not cands:
            print("No unflagged examples available.")
            print("RESULT " + json.dumps({"changes": {}}))
            return
        j = min(cands, key=lambda i: sum(abs(X[i][f] - t[f]) / sd[f] for f in feats))
        ch = {f: X[j][f] for f in feats if X[j][f] != t[f]}
        leaf = None
    else:
        _, ch, leaf = best

    print("Smallest change found (learned from %d methods; a decision tree of smell patterns):" % len(X))
    out = {}
    for f, nv in sorted(ch.items(), key=lambda kv: header[kv[0]]):
        print("  %s: %s -> %s" % (header[f], fmt(t[f]), fmt(nv)))
        out[header[f]] = fmt(nv)
    if leaf is not None:
        print("Similar methods in that region: %d, of which %d flagged." % (leaf["n"], leaf["p"]))
    print("This is a model-based estimate, not a guarantee.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
