import sys
import json

from ask1 import load, to_num
from ask2 import build, feature_stats, vectorize, predict


def flag_rows(path, min_hist=8, k=5):
    header, rows, gi, fidx = build(path)
    flagged = []
    hist_rows = []
    goals = []
    for i, r in enumerate(rows):
        if len(goals) >= min_hist:
            stats = feature_stats(hist_rows, fidx)
            train = [(vectorize(h, fidx, stats), y) for h, y in zip(hist_rows, goals)]
            p = predict(train, vectorize(r, fidx, stats), k=k)
            s = sorted(goals)
            thr = s[max(0, (len(s) - 1) // 4)]
            if p == p and p <= thr:
                flagged.append(i)
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None:
            hist_rows.append(r)
            goals.append(y)
    return flagged, len(rows)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    flagged, n = flag_rows(sys.argv[1])
    print(f"Rows seen: {n}; flagged as likely cheap (top quarter): {len(flagged)}")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
