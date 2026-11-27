import sys
import json
import statistics

from ask1 import load, to_num
from ask2 import build_features, dist

GOAL = "Aws-theano-"


def strange(path, subset=None, k=5, top=5):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    goals = [to_num(r[gi]) if gi < len(r) else None for r in rows]
    cols = build_features(header, rows, gi)
    known = [n for n, g in enumerate(goals) if g is not None]
    if len(known) < 3:
        return [], {}, 0.0
    med = statistics.median(goals[n] for n in known)
    mad = statistics.median(abs(goals[n] - med) for n in known) or \
        (statistics.pstdev([goals[n] for n in known]) or 1.0)
    results = {}
    for t in known:
        if subset is not None and t not in subset:
            continue
        ds = []
        for n in known:
            if n == t:
                continue
            d = dist(cols, t, n)
            if d != float("inf"):
                ds.append((d, n))
        ds.sort()
        ds = ds[:k]
        if not ds:
            continue
        ws = [1.0 / (d + 1e-6) for d, _ in ds]
        pred = sum(w * goals[n] for w, (_, n) in zip(ws, ds)) / sum(ws)
        results[t] = (abs(goals[t] - pred) / mad, goals[t], pred)
    order = sorted(results, key=lambda n: (-results[n][0], n))[:top]
    return order, results, med


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    order, results, med = strange(sys.argv[1], subset)
    print("Runs whose bill fits their settings worst (actual bill vs. what the "
          "most similar other runs would predict):")
    if not order:
        print("  none (not enough data)")
    for n in order:
        s, actual, pred = results[n]
        print(f"  row {n}: actual {actual:.4g}, expected about {pred:.4g}, "
              f"misfit score {s:.2f}")
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main()
