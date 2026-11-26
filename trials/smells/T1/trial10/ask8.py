import csv
import json
import sys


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


def build_tree(X, y, idx, depth, maxd=7, minleaf=4):
    n = len(idx)
    pos = sum(y[i] for i in idx)
    p = pos / n if n else 0.0
    node = {"p": p, "n": n}
    if depth >= maxd or n < 2 * minleaf or pos == 0 or pos == n:
        return node
    best = None
    base = 2 * p * (1 - p) * n
    nf = len(X[0])
    for f in range(nf):
        order = sorted(idx, key=lambda i: X[i][f])
        lp = 0
        for k in range(1, n):
            lp += y[order[k - 1]]
            a, b = X[order[k - 1]][f], X[order[k]][f]
            if a == b or k < minleaf or n - k < minleaf:
                continue
            rp = pos - lp
            pl, pr = lp / k, rp / (n - k)
            g = 2 * pl * (1 - pl) * k + 2 * pr * (1 - pr) * (n - k)
            if best is None or g < best[0]:
                best = (g, f, (a + b) / 2)
    if best is None or best[0] >= base - 1e-9:
        return node
    _, f, t = best
    L = [i for i in idx if X[i][f] <= t]
    R = [i for i in idx if X[i][f] > t]
    node.update(f=f, t=t, l=build_tree(X, y, L, depth + 1, maxd, minleaf),
                r=build_tree(X, y, R, depth + 1, maxd, minleaf))
    return node


def predict(node, x):
    while "f" in node:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["p"]


def used_feats(node, s):
    if "f" in node:
        s[node["f"]] = s.get(node["f"], 0) + node["n"]
        used_feats(node["l"], s)
        used_feats(node["r"], s)


def fmt(v):
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return round(v, 4)


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    inputs = [i for i, h in enumerate(header)
              if i not in goals and not h.endswith("X") and h[:1].isupper()]
    raw = [[num(r[i]) if i < len(r) else None for i in inputs] for r in rows]
    meds = []
    for j in range(len(inputs)):
        vals = sorted(r[j] for r in raw if r[j] is not None)
        meds.append(vals[len(vals) // 2] if vals else 0.0)
    X = [[(v if v is not None else meds[j]) for j, v in enumerate(r)] for r in raw]
    Y = []
    for g in goals:
        Y.append([1 if (num(r[g]) or 0) >= 0.5 else 0 for r in rows])
    idx = list(range(len(X)))
    trees = [build_tree(X, y, idx, 0) for y in Y]
    x0 = X[row]
    cur = [predict(t, x0) for t in trees]
    print("Row %d flags: %s" % (row, ", ".join(
        "%s=%d" % (header[g], Y[k][row]) for k, g in enumerate(goals))))
    print("Model smell probabilities:", [round(c, 3) for c in cur])
    thr = [0.5 if c >= 0.5 else c for c in cur]

    def ok(x):
        for k, t in enumerate(trees):
            p = predict(t, x)
            if thr[k] <= 0:
                if p > 0:
                    return False
            elif p >= thr[k] - 1e-12 and not (thr[k] == cur[k] and p <= cur[k] and cur[k] < 0.5):
                return False
        return True

    if all(c < 0.5 for c in cur):
        thr = [min(0.5, c) for c in cur]
    # strict: need p < 0.5 for all (and already-low ones stay low)
    def good(x):
        for k, t in enumerate(trees):
            p = predict(t, x)
            if cur[k] >= 0.5:
                if p >= 0.5:
                    return False
            else:
                if p > cur[k] + 1e-12:
                    return False
        return True

    if all(c < 0.5 for c in cur):
        print("The model already sees this method as un-flagged; no reliable change found.")
    # scales
    scale = []
    for j in range(len(inputs)):
        col = [r[j] for r in X]
        rng = max(col) - min(col)
        scale.append(rng if rng > 0 else 1.0)

    cands = []
    for j in range(len(inputs)):
        u = sorted(set(r[j] for r in X))
        if len(u) > 60:
            u = [u[int(k * (len(u) - 1) / 59)] for k in range(60)]
        cands.append([v for v in u if v != x0[j]])

    best = None
    for j in range(len(inputs)):
        for v in cands[j]:
            x = list(x0)
            x[j] = v
            if good(x):
                c = abs(v - x0[j]) / scale[j]
                if best is None or (1, c) < best[0]:
                    best = ((1, c), {j: v})
    if best is None:
        s = {}
        for t in trees:
            used_feats(t, s)
        top = sorted(s, key=lambda k: -s[k])[:14]
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                ja, jb = top[a], top[b]
                ca = cands[ja][::max(1, len(cands[ja]) // 15)]
                cb = cands[jb][::max(1, len(cands[jb]) // 15)]
                for va in ca:
                    for vb in cb:
                        x = list(x0)
                        x[ja], x[jb] = va, vb
                        if good(x):
                            c = (abs(va - x0[ja]) / scale[ja] + abs(vb - x0[jb]) / scale[jb])
                            if best is None or (2, c) < best[0]:
                                best = ((2, c), {ja: va, jb: vb})
    if best is None:
        # greedy
        x = list(x0)
        ch = {}
        for _ in range(8):
            move = None
            for j in range(len(inputs)):
                for v in cands[j]:
                    y = list(x)
                    y[j] = v
                    sc = sum(predict(t, y) for t in trees)
                    c = abs(v - x0[j]) / scale[j]
                    key = (sc, c)
                    if move is None or key < move[0]:
                        move = (key, j, v)
            if move is None:
                break
            x[move[1]] = move[2]
            ch[move[1]] = move[2]
            if good(x):
                break
        best = ((len(ch), 0), ch)

    changes = {}
    for j, v in best[1].items():
        changes[header[inputs[j]]] = fmt(v)
        print("Change %s from %s to %s" % (header[inputs[j]], fmt(x0[j]), fmt(v)))
    if not changes:
        print("No change recommended.")
    xn = list(x0)
    for j, v in best[1].items():
        xn[j] = v
    print("Model probabilities after change:", [round(predict(t, xn), 3) for t in trees])
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
