import sys
import json
import statistics

from ask1 import load, to_num
from ask2 import build, column_info, predict

MIN_HISTORY = 8


def run(path, subset=None):
    header, rows, gi, feats = build(path)
    seen_rows = []
    train = []
    flagged = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if len(train) >= MIN_HISTORY:
            goals = [v for _, v in train]
            thr = statistics.quantiles(goals, n=4)[0]
            info = column_info(seen_rows, feats)
            pred = predict(r, train, feats, info, statistics.median(goals))
            if pred <= thr:
                flagged.append(i)
        seen_rows.append(r)
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            train.append((r, v))
    print("Flagged %d of %d rows as likely cheap (predicted to be in best quarter):"
          % (len(flagged), len(rows)))
    print("  " + ", ".join(str(x) for x in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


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
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
