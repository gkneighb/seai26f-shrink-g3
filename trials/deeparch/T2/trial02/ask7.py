import sys
import json

from ask1 import to_num
from ask2 import build, column_info, dist, predict

BUDGET = 12
INIT = 6


def run(path, subset=None):
    header, rows, gi, feats = build(path)
    info = column_info(rows, feats)
    cand = [i for i in range(len(rows)) if subset is None or i in subset]
    if not cand:
        print("No rows available.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return

    labelled = []   # rows whose goal was looked at
    known = []      # (row, value)

    def look(i):
        labelled.append(i)
        r = rows[i]
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            known.append((r, v, i))

    # Phase 1: diverse start via farthest-point sampling on features only
    first = cand[0]
    chosen = [first]
    mind = {i: dist(rows[i], rows[first], feats, info) for i in cand}
    while len(chosen) < min(INIT, len(cand)):
        nxt = max((i for i in cand if i not in chosen), key=lambda i: mind[i])
        chosen.append(nxt)
        for i in cand:
            d = dist(rows[i], rows[nxt], feats, info)
            if d < mind[i]:
                mind[i] = d
    for i in chosen:
        look(i)

    # Phase 2: label the row predicted cheapest
    while len(labelled) < min(BUDGET, len(cand)):
        train = [(r, v) for r, v, _ in known]
        if not train:
            rest = [i for i in cand if i not in labelled]
            look(rest[0])
            continue
        fb = sorted(v for _, v in train)[len(train) // 2]
        best = None
        for i in cand:
            if i in labelled:
                continue
            p = predict(rows[i], train, feats, info, fb, k=3)
            if best is None or p < best[0]:
                best = (p, i)
        look(best[1])

    # Final ranking: actual value for looked-at rows, prediction for the rest
    train = [(r, v) for r, v, _ in known]
    fb = sorted(v for _, v in train)[len(train) // 2] if train else 0.0
    actual = {i: v for _, v, i in known}
    scored = []
    for i in cand:
        if i in actual:
            s = actual[i]
        elif i in labelled:
            continue
        else:
            s = predict(rows[i], train, feats, info, fb, k=3)
        scored.append((s, i))
    scored.sort()
    picks = [i for _, i in scored[:BUDGET]]

    print("Looked at the training bill of %d rows: %s" % (len(labelled), labelled))
    print("Recommended %d runs (best first):" % len(picks))
    for s, i in scored[:BUDGET]:
        tag = "measured" if i in actual else "predicted"
        cfg = ", ".join("%s=%s" % (header[k], rows[i][k]) for k in feats if k < len(rows[i]))
        print("  row %d: %s bill %.6g | %s" % (i, tag, s, cfg))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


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
