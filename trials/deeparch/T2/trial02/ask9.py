import sys
import json
import statistics

from ask1 import to_num
from ask2 import build, column_info, predict


def run(path, subset=None):
    header, rows, gi, feats = build(path)
    feats = [k for k in feats if not header[k].endswith("X")]
    info = column_info(rows, feats)
    known = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            known.append((i, r, v))
    if len(known) < 3:
        print("Not enough rows to judge.")
        print("RESULT " + json.dumps({"strange": []}))
        return
    med = statistics.median([v for _, _, v in known])
    scored = []
    for i, r, v in known:
        train = [(r2, v2) for j, r2, v2 in known if j != i]
        p = predict(r, train, feats, info, med, k=5)
        scored.append((abs(v - p), i, v, p))
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = scored[:5]
    print("Rows whose bill is least consistent with what similar configs cost "
          "(leave-one-out nearest-neighbour prediction):")
    for res, i, v, p in top:
        print("  row %d: actual bill %.6g, expected %.6g, gap %.6g" % (i, v, p, res))
    print("RESULT " + json.dumps({"strange": [i for _, i, _, _ in top]}))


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
