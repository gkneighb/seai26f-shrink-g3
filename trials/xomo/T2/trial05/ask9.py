import json
import sys

from ask1 import load, goal_cols, to_float
from ask2 import feature_cols, build_model, dist


def find_strange(path, k=5, ntop=5):
    header, data = load(path)
    gcols = goal_cols(header)
    cols = feature_cols(header)
    n = len(data)
    info = build_model(header, data, cols, list(range(n)))

    def gv(i, c):
        r = data[i]
        if c >= len(r) or r[c] == "?":
            return None
        return to_float(r[c])

    known = [i for i in range(n) if all(gv(i, c) is not None for c in gcols)]
    lo, hi = {}, {}
    for c in gcols:
        vs = [gv(i, c) for i in known]
        lo[c], hi[c] = (min(vs), max(vs)) if vs else (0.0, 0.0)

    def norm(i, c):
        span = hi[c] - lo[c]
        return (gv(i, c) - lo[c]) / span if span else 0.0

    scores = []
    for t in known:
        ds = sorted((dist(info, data[t], data[i]), i) for i in known if i != t)[:k]
        if not ds:
            continue
        ws = [1.0 / (d + 1e-6) for d, _ in ds]
        tot = 0.0
        for c in gcols:
            p = sum(w * norm(i, c) for w, (_, i) in zip(ws, ds)) / sum(ws)
            e = norm(t, c) - p
            tot += e * e
        scores.append(((tot / len(gcols)) ** 0.5, t))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return header, data, scores[:ntop]


def main():
    header, data, top = find_strange(sys.argv[1])
    print("Plans whose goals least fit what similar plans achieve (most strange first):")
    for s, i in top:
        print(f"row {i}: misfit={s:.4f}")
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main()
