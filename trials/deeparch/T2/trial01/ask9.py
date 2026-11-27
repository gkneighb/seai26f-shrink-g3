import sys
import json
import math

from ask1 import load
from ask2 import num, build, vec, predict, GOAL


def strange(header, rows, top=5):
    gi, feats, cols = build(header, rows)
    data = []
    for i, r in enumerate(rows):
        if len(r) <= gi:
            continue
        y = num(r[gi])
        if y is None:
            continue
        data.append((i, vec(r, feats, cols), y))
    if len(data) < 3:
        return [], {}
    use_log = all(y > 0 for _, _, y in data)
    f = (lambda v: math.log(v)) if use_log else (lambda v: v)
    scored = []
    for a, (i, x, y) in enumerate(data):
        train = [(t, f(v)) for b, (_, t, v) in enumerate(data) if b != a]
        g = predict(x, train, k=min(5, len(train)))
        scored.append((abs(f(y) - g), i, y, g))
    scored.sort(key=lambda s: -s[0])
    return scored[:top], use_log


def main():
    path = sys.argv[1]
    header, rows = load(path)
    top, use_log = strange(header, rows)
    print("Runs whose training bill is least consistent with what similar settings cost")
    print("(leave-one-out nearest-neighbour prediction, %s scale):"
          % ("log" if use_log else "raw"))
    for res, i, y, g in top:
        gg = math.exp(g) if use_log else g
        print("row %d: actual bill %.4g, expected about %.4g (residual %.3g)"
              % (i, y, gg, res))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main()
