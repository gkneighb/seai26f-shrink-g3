import sys
import json

from ask1 import load, goal_indices, to_num
from ask2 import feature_indices, build_ranges, distance


def strange(path, k=5, top=5):
    header, data = load(path)
    gi = goal_indices(header)
    feats = feature_indices(header)
    ranges = build_ranges(header, data, feats)
    rows = {}
    for r, row in enumerate(data):
        v = [to_num(row[i]) if i < len(row) else None for i in gi]
        if v and all(x is not None for x in v):
            rows[r] = v
    if len(rows) < 2:
        return header, []
    ids = list(rows)
    lo = [min(rows[r][j] for r in ids) for j in range(len(gi))]
    hi = [max(rows[r][j] for r in ids) for j in range(len(gi))]
    spans = [(h - l) if h > l else 1.0 for l, h in zip(lo, hi)]
    scores = []
    for t in ids:
        near = sorted(
            (distance(header, data[t], data[r], feats, ranges), r)
            for r in ids if r != t
        )[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in near]
        sw = sum(ws)
        err = 0.0
        for j in range(len(gi)):
            p = sum(w * rows[r][j] for w, (_, r) in zip(ws, near)) / sw
            err += ((rows[t][j] - p) / spans[j]) ** 2
        scores.append(((err / len(gi)) ** 0.5, t))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return header, scores[:top]


def main():
    header, best = strange(sys.argv[1])
    print("Plans whose goal numbers (effort, months, defects, risk) least fit their similar plans:")
    for e, r in best:
        print(f"row {r}: misfit={e:.4f}")
    print("RESULT " + json.dumps({"strange": [r for _, r in best]}))


if __name__ == "__main__":
    main()
