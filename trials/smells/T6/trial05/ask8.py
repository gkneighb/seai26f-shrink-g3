import sys, json
from ezr import Tbl, csv, some, srand


def known(t, r):
    g = [r[y.at] for y in t.cols.y]
    return all(isinstance(v, (int, float)) for v in g)


def probs(t, row, pool, k=7):
    near = sorted((t.distx(row, p), j) for j, p in enumerate(pool))[:k]
    w = [1.0 / (d + 0.05) for d, _ in near]
    out = []
    for y in t.cols.y:
        out.append(sum(wi * float(pool[j][y.at]) for wi, (_, j) in zip(w, near)) / sum(w))
    return out


def cost(c, a, b):
    if isinstance(a, bool) or isinstance(b, bool) or not hasattr(c, "mu"):
        return 1.0
    return abs(c.norm(a) - c.norm(b))


def candidates(t, c, pool, cur):
    vals = [p[c.at] for p in pool if p[c.at] != "?"]
    if not vals:
        return []
    if hasattr(c, "mu") and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        xs = sorted(set(vals))
        if len(xs) > 12:
            xs = sorted({xs[int(q * (len(xs) - 1) / 11)] for q in range(12)})
    else:
        xs = sorted(set(vals), key=str)
    return [v for v in xs if v != cur]


def main(path, i):
    t = Tbl(csv(path))
    row = list(t.rows[i])
    srand(1)
    lab = [r for j, r in enumerate(t.rows) if j != i and known(t, r)]
    pool = some(lab, 600) if len(lab) > 600 else lab
    names = [c.name for c in t.cols.y]
    if not pool:
        print("No labelled rows to learn from.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    clean = [p for p in pool if all(p[y.at] == 0 for y in t.cols.y)] or pool
    cur = probs(t, row, pool)
    print("Predicted smell scores now:", dict(zip(names, [round(x, 3) for x in cur])))
    changes = {}
    for _ in range(4):
        if max(cur) < 0.5:
            break
        opts = []
        for c in t.cols.x:
            for v in candidates(t, c, clean, row[c.at]):
                old = row[c.at]
                row[c.at] = v
                p = probs(t, row, pool)
                row[c.at] = old
                opts.append((max(p) >= 0.5, cost(c, old, v), max(p), sum(p), c, v, p))
        if not opts:
            break
        ok = [o for o in opts if not o[0]]
        if ok:
            best = min(ok, key=lambda o: (o[1], o[2]))
        else:
            best = min(opts, key=lambda o: (o[2], o[3], o[1]))
            if best[2] >= max(cur) - 1e-9:
                break
        _, _, _, _, c, v, p = best
        row[c.at] = v
        changes[c.name] = v
        cur = p
    print("Recommended changes (input columns):", changes)
    print("Predicted smell scores after:", dict(zip(names, [round(x, 3) for x in cur])))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
