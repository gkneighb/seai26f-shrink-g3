import json
import sys

from ask1 import load, goal_indices, to_float, rank
from ask2 import feature_indices, build_stats, dist


def run(header, rows):
    gi = goal_indices(header)
    feats = feature_indices(header, gi)
    flagged = []
    seen = []
    cache = {}
    stats = {}
    thr = None
    last = 0
    warm = 12
    k = 5
    for r, row in enumerate(rows):
        if cache and thr is not None and len(cache) >= warm:
            ds = sorted((dist(header, row, rows[t], feats, stats), t) for t in cache)[:k]
            ws = [1.0 / (d + 1e-3) for d, _ in ds]
            pred = sum(w * cache[t] for w, (_, t) in zip(ws, ds)) / sum(ws)
            if pred <= thr:
                flagged.append(r)
        # goals now revealed
        vals = [to_float(row[i]) if i < len(row) else None for i in gi]
        if all(v is not None for v in vals):
            seen.append(r)
        if len(seen) >= 4 and (len(seen) - last >= 10 or not cache):
            last = len(seen)
            _, scored = rank(header, rows, seen)
            cache = {rr: s for s, rr in scored}
            stats = build_stats(header, rows, feats, list(cache))
            sc = sorted(cache.values())
            thr = sc[max(0, int(len(sc) * 0.25) - 1)] if sc else None
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"flagged": []}')
        return
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print("Rows flagged on arrival as likely top-quarter plans "
          "(nearest-neighbour estimate from earlier rows only):")
    print(", ".join(map(str, flagged)) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
