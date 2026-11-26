import sys
import json

from ask1 import to_num
from ask2 import build, feature_stats, vectorize, predict


def find_strange(path, k=5, top_n=5):
    header, rows, gi, fidx = build(path)
    stats = feature_stats(rows, fidx)
    items = []
    for i, r in enumerate(rows):
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None:
            items.append((i, vectorize(r, fidx, stats), y))
    if len(items) < 3:
        return [], []
    ys = sorted(y for _, _, y in items)
    n = len(ys)
    med = ys[n // 2]
    mad = sorted(abs(y - med) for y in ys)[n // 2]
    scale = mad * 1.4826 or (max(ys) - min(ys)) or 1.0
    scored = []
    for i, v, y in items:
        train = [(x, t) for j, x, t in items if j != i]
        p = predict(train, v, k=min(k, len(train)))
        if p != p:
            continue
        scored.append((abs(y - p) / scale, i, y, p))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored[:top_n], scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    top, allsc = find_strange(sys.argv[1])
    print(f"Rows with a bill checked: {len(allsc)}")
    print("Rows whose bill fits their settings worst (actual vs. what similar configs cost):")
    for s, i, y, p in top:
        print(f"  row {i}: actual bill {y:.4f}, expected about {p:.4f} (deviation score {s:.2f})")
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


if __name__ == "__main__":
    main()
