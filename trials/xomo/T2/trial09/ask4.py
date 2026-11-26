import sys
import json

from ask1 import load, goal_indexes, score_rows
from ask2 import feature_indexes, col_ranges, dist


def run(header, rows, warm=8, k=5, q=0.25):
    gi = goal_indexes(header)
    fi = feature_indexes(header, gi)
    flagged = []
    for n in range(len(rows)):
        if n >= warm:
            scored, _, _ = score_rows(header, rows, set(range(n)))
            if len(scored) >= warm:
                sc = {r: d for d, r in scored}
                ds = sorted(sc.values())
                thr = ds[max(0, int(len(ds) * q) - 1)]
                rng = col_ranges(rows[:n + 1], fi, header)
                cands = sorted((dist(rows[n], rows[r], fi, header, rng), r)
                               for r in sc)[:k]
                ws = [1.0 / (d + 1e-3) for d, _ in cands]
                pred = sum(w * sc[r] for w, (_, r) in zip(ws, cands)) / sum(ws)
                if pred <= thr:
                    flagged.append(n)
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print("Rows flagged on arrival as likely top-quarter plans "
          "(neighbour-based prediction from earlier rows only):")
    print(", ".join(map(str, flagged)) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
