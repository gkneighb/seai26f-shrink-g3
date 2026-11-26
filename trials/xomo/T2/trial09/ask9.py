import sys
import json

from ask1 import load, goal_indexes
from ask2 import feature_indexes, col_ranges, dist, build


def strangeness(header, rows, k=5):
    gi = goal_indexes(header)
    fi = feature_indexes(header, gi)
    train = build(header, rows, gi)
    rng = col_ranges(rows, fi, header)
    ids = list(train)
    if len(ids) < 3:
        return [], gi
    sd = []
    for j in range(len(gi)):
        xs = [train[n][j] for n in ids]
        m = sum(xs) / len(xs)
        s = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
        sd.append(s if s > 0 else 1.0)
    cache = {}

    def d(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = dist(rows[a], rows[b], fi, header, rng)
        return cache[key]

    out = []
    for t in ids:
        near = sorted((d(t, n), n) for n in ids if n != t)[:k]
        ws = [1.0 / (x + 1e-3) for x, _ in near]
        sw = sum(ws)
        tot = 0.0
        for j in range(len(gi)):
            p = sum(w * train[n][j] for w, (_, n) in zip(ws, near)) / sw
            tot += ((train[t][j] - p) / sd[j]) ** 2
        out.append(((tot / len(gi)) ** 0.5, t))
    out.sort(key=lambda x: (-x[0], x[1]))
    return out, gi


def main():
    header, rows = load(sys.argv[1])
    out, gi = strangeness(header, rows)
    print("Rows whose goals (%s) differ most from those of the 5 most similar plans:"
          % ", ".join(header[i] for i in gi))
    print("Score = RMS of standardised gap between actual and neighbour-predicted goals.")
    top = out[:5]
    for s, n in top:
        vals = ", ".join("%s=%s" % (header[i], rows[n][i].strip()) for i in gi)
        print("row %d: strangeness %.3f; %s" % (n, s, vals))
    print("RESULT " + json.dumps({"strange": [n for _, n in top]}))


if __name__ == "__main__":
    main()
