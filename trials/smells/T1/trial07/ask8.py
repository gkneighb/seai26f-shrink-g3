import csv
import json
import sys
from itertools import combinations

GOALS = ["Is_LM+", "Is_FE+"]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except Exception:
        return None


def build_tree(X, y, depth, max_depth=6, min_leaf=5):
    n = len(y)
    pos = sum(y)
    if depth >= max_depth or pos == 0 or pos == n or n < 2 * min_leaf:
        return ("leaf", 1 if pos * 2 >= n and pos > 0 else 0)
    best = None
    base = 2 * (pos / n) * (1 - pos / n) * n
    nf = len(X[0])
    for j in range(nf):
        vals = sorted(set(r[j] for r in X))
        if len(vals) < 2:
            continue
        mids = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
        if len(mids) > 16:
            step = len(mids) / 16
            mids = [mids[int(i * step)] for i in range(16)]
        for t in mids:
            ln = lp = 0
            for r, yy in zip(X, y):
                if r[j] <= t:
                    ln += 1
                    lp += yy
            rn = n - ln
            rp = pos - lp
            if ln < min_leaf or rn < min_leaf:
                continue
            g = 2 * (lp / ln) * (1 - lp / ln) * ln + 2 * (rp / rn) * (1 - rp / rn) * rn
            if best is None or g < best[0]:
                best = (g, j, t)
    if best is None or best[0] >= base - 1e-9:
        return ("leaf", 1 if pos * 2 >= n else 0)
    _, j, t = best
    li = [i for i, r in enumerate(X) if r[j] <= t]
    ri = [i for i, r in enumerate(X) if r[j] > t]
    left = build_tree([X[i] for i in li], [y[i] for i in li], depth + 1, max_depth, min_leaf)
    right = build_tree([X[i] for i in ri], [y[i] for i in ri], depth + 1, max_depth, min_leaf)
    return ("node", j, t, left, right)


def predict(tree, x):
    while tree[0] == "node":
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree[1]


def collect(tree, out):
    if tree[0] == "node":
        out.append((tree[1], tree[2]))
        collect(tree[3], out)
        collect(tree[4], out)


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    goal_idx = [header.index(g) for g in GOALS if g in header]
    in_idx = [i for i, h in enumerate(header)
              if h not in GOALS and not h.endswith("X") and h[:1].isupper()
              and not h.endswith("+") and not h.endswith("-")]
    names = [header[i] for i in in_idx]

    cols = [[to_num(r[i]) if i < len(r) else None for r in rows] for i in in_idx]
    fill = []
    for c in cols:
        v = sorted(a for a in c if a is not None)
        fill.append(v[len(v) // 2] if v else 0.0)
    X = [[(cols[j][k] if cols[j][k] is not None else fill[j]) for j in range(len(in_idx))]
         for k in range(len(rows))]
    Ys = []
    for gi in goal_idx:
        Ys.append([1 if (to_num(r[gi]) or 0) >= 0.5 else 0 for r in rows])

    if idx < 0 or idx >= len(rows):
        print("Row out of range")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    x0 = X[idx]
    cur = [Y[idx] for Y in Ys]
    print(f"Row {idx}: current flags " + ", ".join(f"{GOALS[i]}={cur[i]}" for i in range(len(cur))))
    if not any(cur):
        print("Method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    trees = [build_tree(X, Y, 0) for Y in Ys]

    def flagged(x):
        return any(predict(t, x) for t in trees)

    used = []
    for t in trees:
        collect(t, used)
    rng = []
    for j in range(len(in_idx)):
        vs = [r[j] for r in X]
        rng.append((max(vs) - min(vs)) or 1.0)
    uniq = [sorted(set(r[j] for r in X)) for j in range(len(in_idx))]

    cand = {}
    for j, t in used:
        u = uniq[j]
        lo = [v for v in u if v <= t]
        hi = [v for v in u if v > t]
        s = cand.setdefault(j, set())
        if lo:
            s.add(lo[-1])
        if hi:
            s.add(hi[0])
        # also extremes beyond the threshold for robustness
        if lo:
            s.add(lo[0])
        if hi:
            s.add(hi[-1])
    options = []
    for j, s in cand.items():
        for v in s:
            if v != x0[j]:
                options.append((j, v, abs(v - x0[j]) / rng[j]))

    def cost(ch):
        return sum(c for _, _, c in ch) + 0.01 * len(ch)

    best = None
    if flagged(x0):
        pass
    for size in (1, 2, 3):
        found = None
        for combo in combinations(options, size):
            js = [c[0] for c in combo]
            if len(set(js)) < size:
                continue
            x = list(x0)
            for j, v, _ in combo:
                x[j] = v
            if not flagged(x):
                cst = cost(combo)
                if found is None or cst < found[0]:
                    found = (cst, combo)
        if found:
            best = found
            break

    if best is None:
        print("No small change found that un-flags this method under the learned model.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    changes = {}
    print("Smallest change found (per a decision-tree model learned from the data) that un-flags it:")
    for j, v, _ in best[1]:
        changes[names[j]] = fmt(v)
        print(f"  {names[j]}: {fmt(x0[j])} -> {fmt(v)}")
    print("Predicted result: Is_LM+ = 0 and Is_FE+ = 0")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
