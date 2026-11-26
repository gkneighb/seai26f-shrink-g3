import sys
import json
import math

from ask1 import load, goal_columns, to_num
from ask2 import feature_columns, build_ranges, distance, cell


def strangeness(path, k=5):
    header, data = load(path)
    gcols = goal_columns(header)
    feats = [i for i in feature_columns(header) if header[i] != "DATA"]
    rows = [r for r in range(len(data))
            if any(to_num(cell(data[r], g)) is not None for g in gcols)]
    ranges = build_ranges(header, data, feats, rows)
    lo, hi = {}, {}
    for g in gcols:
        v = [to_num(cell(data[r], g)) for r in rows]
        v = [x for x in v if x is not None]
        lo[g] = min(v) if v else 0.0
        hi[g] = max(v) if v else 1.0

    def norm(g, x):
        rng = hi[g] - lo[g]
        return (x - lo[g]) / rng if rng > 0 else 0.0

    scores = {}
    for r in rows:
        dists = sorted((distance(header, data[r], data[t], feats, ranges), t)
                       for t in rows if t != r)[:k]
        if not dists:
            scores[r] = 0.0
            continue
        w = [1.0 / (d + 1e-6) for d, _ in dists]
        tot, cnt = 0.0, 0
        for g in gcols:
            x = to_num(cell(data[r], g))
            if x is None:
                continue
            num = den = 0.0
            for wi, (_, t) in zip(w, dists):
                y = to_num(cell(data[t], g))
                if y is not None:
                    num += wi * norm(g, y)
                    den += wi
            if den == 0:
                continue
            e = norm(g, x) - num / den
            tot += e * e
            cnt += 1
        scores[r] = math.sqrt(tot / cnt) if cnt else 0.0
    ranked = sorted(rows, key=lambda r: (-scores[r], r))
    return ranked, scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    ranked, scores = strangeness(sys.argv[1])
    top = ranked[:5]
    print("Plans whose goal numbers least match those of the most similar plans")
    print("(by their settings), strangest first:")
    for r in top:
        print(f"row {r}: mismatch {scores[r]:.3f}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
