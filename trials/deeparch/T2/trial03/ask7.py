import json
import sys

from ask1 import load
from ask2 import to_float, dist, predict

GOAL = "Aws-theano-"
BUDGET = 12
INIT = 5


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


def feature_ranges(rows, cand, feats):
    ranges = {}
    for j in feats:
        nums = [to_float(rows[i][j]) for i in cand if j < len(rows[i])]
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
    cand = [i for i in range(len(rows)) if subset is None or i in subset]
    if not cand:
        return [], [], header, rows
    ranges = feature_ranges(rows, cand, feats)

    labelled = []
    known = {}

    def label(i):
        labelled.append(i)
        s = rows[i][gi].strip() if gi < len(rows[i]) else "?"
        v = to_float(s) if s not in ("?", "") else None
        if v is not None:
            known[i] = v

    # diverse start: farthest-point on features only
    first = cand[0]
    label(first)
    while len(labelled) < min(INIT, len(cand), BUDGET):
        best, bd = None, -1
        for i in cand:
            if i in labelled:
                continue
            d = min(dist(rows[i], rows[j], feats, ranges) for j in labelled)
            if d > bd:
                best, bd = i, d
        if best is None:
            break
        label(best)

    # exploit: label the row predicted cheapest
    while len(labelled) < min(BUDGET, len(cand)):
        train = list(known.items())
        if not train:
            rest = [i for i in cand if i not in labelled]
            label(rest[0])
            continue
        k = min(5, len(train))
        best, bp = None, None
        for i in cand:
            if i in labelled:
                continue
            p = predict(rows[i], rows, train, feats, ranges, k=k)
            if bp is None or p < bp:
                best, bp = i, p
        if best is None:
            break
        label(best)

    train = list(known.items())
    scores = []
    for i in cand:
        if i in known:
            scores.append((known[i], i))
        elif train:
            scores.append((predict(rows[i], rows, train, feats, ranges,
                                   k=min(5, len(train))), i))
        else:
            scores.append((float("inf"), i))
    scores.sort()
    picks = [i for _, i in scores[:BUDGET]]
    return labelled, picks, header, rows, known, dict((i, v) for v, i in scores)


def main(argv):
    subset = parse_subset(argv[2:])
    out = run(argv[1], subset)
    if len(out) == 4:
        print("No rows to choose from.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    labelled, picks, header, rows, known, score = out
    print(f"Looked at the bills of {len(labelled)} rows: {labelled}")
    print("Recommended runs (best first):")
    for i in picks:
        tag = "known bill" if i in known else "predicted bill"
        params = ", ".join(f"{h}={rows[i][j]}" for j, h in enumerate(header)
                           if h != GOAL and j < len(rows[i]))
        print(f"row {i}: {tag} {score[i]:.6g} | {params}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv)
