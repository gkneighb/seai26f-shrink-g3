import json
import math
import sys

from ask1 import load, goal_indices, to_float
from ask2 import feature_indices, build_stats, predict


def strange(header, rows):
    gi = goal_indices(header)
    feats = feature_indices(header, gi)
    train = []
    for r, row in enumerate(rows):
        v = [to_float(row[i]) if i < len(row) else None for i in gi]
        if all(x is not None for x in v):
            train.append(r)
    if len(train) < 3 or not gi:
        return gi, []
    stats = build_stats(header, rows, feats, train)
    sd = []
    for g in gi:
        vs = [to_float(rows[r][g]) for r in train]
        m = sum(vs) / len(vs)
        s = math.sqrt(sum((x - m) ** 2 for x in vs) / len(vs))
        sd.append(s if s > 0 else 1.0)
    out = []
    for t in train:
        pool = [r for r in train if r != t]
        p = predict(header, rows, t, pool, feats, gi, stats)
        errs = []
        for k, g in enumerate(gi):
            errs.append((to_float(rows[t][g]) - p[header[g]]) / sd[k])
        score = math.sqrt(sum(e * e for e in errs) / len(errs))
        out.append((score, t, errs, [p[header[g]] for g in gi]))
    out.sort(key=lambda x: (-x[0], x[1]))
    return gi, out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"strange": []}')
        return
    header, rows = load(sys.argv[1])
    gi, res = strange(header, rows)
    top = res[:5]
    print("Plans whose goal numbers least fit their own description "
          "(compared with the 5 most similar other plans; score = RMS "
          "error in standard deviations):")
    for score, r, errs, pr in top:
        parts = []
        for k, g in enumerate(gi):
            parts.append(f"{header[g]}={rows[r][g].strip()} (expected ~{pr[k]:.2f})")
        print(f"row {r}: score {score:.3f}; " + ", ".join(parts))
    print("RESULT " + json.dumps({"strange": [r for _, r, _, _ in top]}))


if __name__ == "__main__":
    main()
