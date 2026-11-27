import sys
import json
import itertools

from ask1 import load, parse_goal
from ask2 import feature_matrix, build_model, normalize, predict


def fmtv(v):
    if v == int(v):
        return int(v)
    return v


def candidates(raw, k, idx, cur):
    vs = sorted(set(raw[i][k] for i in idx if raw[i][k] is not None))
    return [v for v in vs if v != cur]


def thin(vs, m):
    if len(vs) <= m:
        return vs
    return sorted(set(vs[int(j * (len(vs) - 1) / (m - 1))] for j in range(m)))


def main():
    path = sys.argv[1]
    t = int(sys.argv[2])
    header, rows = load(path)
    goals = dict(parse_goal(header, rows))
    cols, raw = feature_matrix(header, rows)
    ys = sorted(goals.values())
    if not ys or t < 0 or t >= len(rows):
        print("Cannot analyse this row.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    m = len(ys) // 2
    med = ys[m] if len(ys) % 2 else (ys[m - 1] + ys[m]) / 2.0

    idx = list(goals.keys())
    means, stds = build_model(raw, idx)
    train_idx = [i for i in idx if i != t]
    train = [(normalize(raw[i], means, stds), goals[i]) for i in train_idx]
    kk = min(5, len(train))
    base = list(raw[t])
    for k in range(len(base)):
        if base[k] is None:
            base[k] = means[k]

    def pred(vec):
        return predict(normalize(vec, means, stds), train, k=kk)

    cur_pred = pred(base)
    actual = goals.get(t)
    print("Median bill over all rows: %.4f" % med)
    if actual is not None:
        print("Row %d actual bill: %.4f (model estimate %.4f)" % (t, actual, cur_pred))
    else:
        print("Row %d predicted bill: %.4f" % (t, cur_pred))
    cur = actual if actual is not None else cur_pred
    if cur <= med:
        print("This config is not above the typical run; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    nf = len(base)
    cand = {k: candidates(raw, k, train_idx, base[k]) for k in range(nf)}

    def cost(ch):
        return sum(abs(v - base[k]) / stds[k] for k, v in ch.items())

    def search(sets):
        best = None
        for r, ks in sets:
            lists = [cand[k] for k in ks]
            for combo in itertools.product(*lists):
                vec = list(base)
                for k, v in zip(ks, combo):
                    vec[k] = v
                p = pred(vec)
                if p < med:
                    ch = dict(zip(ks, combo))
                    c = cost(ch)
                    if best is None or c < best[0]:
                        best = (c, ch, p)
        return best

    best = search([(1, (k,)) for k in range(nf) if cand[k]])
    if best is None:
        for k in cand:
            cand[k] = thin(cand[k], 10)
        pairs = [(2, p) for p in itertools.combinations(range(nf), 2)
                 if cand[p[0]] and cand[p[1]]]
        best = search(pairs)
    if best is None:
        # fallback: move toward the cheapest known configs
        order = sorted(train_idx, key=lambda i: goals[i])[:3]
        for i in order:
            ch = {k: raw[i][k] for k in range(nf)
                  if raw[i][k] is not None and raw[i][k] != base[k]}
            vec = list(base)
            for k, v in ch.items():
                vec[k] = v
            p = pred(vec)
            if best is None or p < best[2]:
                best = (cost(ch), ch, p)

    if best is None:
        print("No change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    c, ch, p = best
    changes = {}
    print("Smallest recommended change (expected bill %.4f, below median %.4f):" % (p, med))
    for k, v in sorted(ch.items()):
        name = header[cols[k]]
        old = rows[t][cols[k]]
        print("  %s: %s -> %s" % (name, old, fmtv(v)))
        changes[name] = fmtv(v)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
