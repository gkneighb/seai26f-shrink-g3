import sys
import json

from ask1 import load, to_num
from ask2 import feature_stats, vec, predict

GOAL = "Aws-theano-"
WARMUP = 8


def run(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]

    seen_idx = []
    seen_y = []
    flagged = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if len(seen_y) >= WARMUP:
            stats = feature_stats(rows, feats, seen_idx)
            if stats:
                tv = [vec(rows[j], stats) for j in seen_idx]
                p = predict(tv, seen_y, vec(r, stats), k=5)
                ys = sorted(seen_y)
                thr = ys[int(0.25 * (len(ys) - 1))]
                if p <= thr:
                    flagged.append(i)
        g = to_num(r[gi]) if gi < len(r) else None
        if g is not None:
            seen_idx.append(i)
            seen_y.append(g)

    print(f"Processed rows in arrival order; flagged {len(flagged)} configs as likely cheap "
          f"(predicted bill in the lowest quarter of those seen so far).")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.split(","):
                p = p.strip()
                if p.isdigit():
                    subset.add(int(p))
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
