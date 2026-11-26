import json
import sys
import statistics

from ask1 import load
from ask2 import build_model, predict

GOAL = "Aws-theano-"
K = 5
TOP = 5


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


def run(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL)
    feats, train, targets, ranges = build_model(header, rows, gi)
    if subset is not None:
        train = [t for t in train if t[0] in subset]
    res = []
    if len(train) < 3:
        return res, header, rows
    for n, (i, v) in enumerate(train):
        others = train[:n] + train[n + 1:]
        try:
            p = predict(rows[i], rows, others, feats, ranges, k=min(K, len(others)))
        except Exception:
            continue
        res.append((i, v, p, v - p))
    return res, header, rows


def main(argv):
    subset = parse_subset(argv[2:])
    res, header, rows = run(argv[1], subset)
    if not res:
        print("Not enough data to judge which bills are strange.")
        print("RESULT " + json.dumps({"strange": []}))
        return
    diffs = [r[3] for r in res]
    med = statistics.median(diffs)
    mad = statistics.median([abs(d - med) for d in diffs]) or 1e-12
    scored = []
    for i, v, p, d in res:
        z = (d - med) / (1.4826 * mad)
        scored.append((abs(z), z, i, v, p))
    scored.sort(key=lambda t: (-t[0], t[2]))
    print(f"Checked {len(res)} runs: each bill compared with what its nearest "
          f"neighbours in settings would predict.")
    print("Strangest runs (bill least consistent with settings):")
    top = scored[:TOP]
    for az, z, i, v, p in top:
        kind = "higher" if z > 0 else "lower"
        print(f"row {i}: bill {v:.6g} vs expected {p:.6g} ({kind} than expected, robust z {z:.2f})")
    print("RESULT " + json.dumps({"strange": [t[2] for t in top]}))


if __name__ == "__main__":
    main(sys.argv)
