import sys
import json
from ask1 import load
from ask2 import to_float, GOAL
from ask7 import features, predict


def strange_rows(header, rows, top=5):
    norm = features(header, rows)
    goal = header.index(GOAL)
    ys = {}
    for n, r in enumerate(rows):
        if len(r) > goal:
            v = to_float(r[goal])
            if v is not None:
                ys[n] = v
    res = []
    for n, y in ys.items():
        known = {m: v for m, v in ys.items() if m != n}
        if not known:
            continue
        p = predict(norm[n], known, norm, k=5)
        res.append((abs(y - p), n, y, p))
    res.sort(key=lambda t: (-t[0], t[1]))
    return res[:top]


def main():
    header, rows = load(sys.argv[1])
    top = strange_rows(header, rows)
    print("Rows whose bill fits their settings worst "
          "(actual vs. estimate from similar other runs):")
    for r, n, y, p in top:
        print(f"row {n}: actual bill = {y:.4f}, expected ~ {p:.4f}, gap = {r:.4f}")
    print("RESULT " + json.dumps({"strange": [n for _, n, _, _ in top]}))


if __name__ == "__main__":
    main()
