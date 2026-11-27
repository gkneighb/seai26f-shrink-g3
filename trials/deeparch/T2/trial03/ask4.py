import json
import sys

from ask1 import load
from ask2 import to_float, predict

GOAL = "Aws-theano-"
WARMUP = 8
QUANTILE = 0.3
K = 5


def parse_subset(args):
    if not args:
        return None
    s = set()
    for a in args:
        for p in a.replace(",", " ").split():
            try:
                s.add(int(p))
            except ValueError:
                pass
    return s


def feature_ranges(rows, train, feats):
    ranges = {}
    for j in feats:
        nums = [to_float(rows[i][j]) for i, _ in train if j < len(rows[i])]
        nums = [x for x in nums if x is not None]
        if nums and max(nums) > min(nums):
            ranges[j] = (min(nums), max(nums) - min(nums))
        else:
            ranges[j] = None
    return ranges


def run(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    feats = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    train = []
    flagged = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if len(train) >= WARMUP:
            try:
                ranges = feature_ranges(rows, train, feats)
                pred = predict(r, rows, train, feats, ranges, k=min(K, len(train)))
                vals = sorted(v for _, v in train)
                thr = vals[int(QUANTILE * (len(vals) - 1))]
                if pred <= thr:
                    flagged.append(i)
                    print(f"row {i}: flagged, predicted bill {pred:.6g} <= threshold {thr:.6g}")
            except Exception:
                pass
        s = r[gi].strip() if gi < len(r) else "?"
        v = to_float(s) if s not in ("?", "") else None
        if v is not None:
            train.append((i, v))
    print(f"Flagged {len(flagged)} rows likely to be cheap.")
    return flagged


def main(argv):
    subset = parse_subset(argv[2:])
    flagged = run(argv[1], subset)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv)
