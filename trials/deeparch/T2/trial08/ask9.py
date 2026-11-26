import json
import math
import sys

from ask1 import load, to_num
from ask2 import goal_cols, feature_cols


def strange_scores(header, rows, k=7):
    goals = goal_cols(header)
    feats = feature_cols(header, goals)
    goal = header.index("Aws-theano-")
    raw = [[to_num(r[c]) if c < len(r) else None for c in feats] for r in rows]
    nf = len(feats)
    means, stds = [], []
    for j in range(nf):
        col = [x[j] for x in raw if x[j] is not None]
        if col:
            m = sum(col) / len(col)
            s = math.sqrt(sum((a - m) ** 2 for a in col) / len(col)) or 1.0
        else:
            m, s = 0.0, 1.0
        means.append(m)
        stds.append(s)
    X = [[((a if a is not None else means[j]) - means[j]) / stds[j]
          for j, a in enumerate(x)] for x in raw]
    bills = {}
    for i, r in enumerate(rows):
        v = to_num(r[goal]) if goal < len(r) else None
        if v is not None:
            bills[i] = v
    if len(bills) < 3:
        return []
    vals = list(bills.values())
    m = sum(vals) / len(vals)
    gsd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
    idx = list(bills)
    scores = []
    for i in idx:
        d = []
        for l in idx:
            if l == i:
                continue
            d.append((math.sqrt(sum((a - b) ** 2 for a, b in zip(X[i], X[l]))), bills[l]))
        d.sort(key=lambda p: p[0])
        nb = d[:k]
        ws = [1.0 / (dd + 1e-6) for dd, _ in nb]
        sw = sum(ws)
        pred = sum(w * y for w, (_, y) in zip(ws, nb)) / sw
        nm = sum(y for _, y in nb) / len(nb)
        lsd = math.sqrt(sum((y - nm) ** 2 for _, y in nb) / len(nb))
        scale = max(lsd, 0.1 * gsd)
        scores.append((abs(bills[i] - pred) / scale, i, bills[i], pred))
    scores.sort(key=lambda t: -t[0])
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = strange_scores(header, rows)
    top = scores[:5]
    print("Runs whose bill doesn't fit their settings "
          "(actual vs. estimate from similar configs):")
    for s, i, y, p in top:
        print(f"  row {i}: bill={y:.4g}, expected~{p:.4g}, score={s:.2f}")
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main()
