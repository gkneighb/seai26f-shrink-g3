import sys
import json

from ask1 import load
from ask2 import num, build, vec, predict, GOAL
from ask5 import analyse


def bill(header, rows, idx, gi, feats, cols):
    r = rows[idx]
    y = num(r[gi]) if len(r) > gi else None
    if y is not None:
        return y, False
    train = []
    for i, t in enumerate(rows):
        if i in (idx,) or len(t) <= gi:
            continue
        v = num(t[gi])
        if v is None:
            continue
        train.append((vec(t, feats, cols), v))
    if not train:
        return float("inf"), True
    return predict(vec(r, feats, cols), train), True


def main():
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    gi, feats, cols = build(header, rows)
    ya, ea = bill(header, rows, ia, gi, feats, cols)
    yb, eb = bill(header, rows, ib, gi, feats, cols)
    better = "a" if ya <= yb else "b"
    ra, rb = rows[ia], rows[ib]
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    print("Row a (%d): %s bill %.4g" % (ia, "estimated" if ea else "actual", ya))
    print("Row b (%d): %s bill %.4g" % (ib, "estimated" if eb else "actual", yb))
    print("Launch row %s: lower expected training bill." % better)

    reasons = []
    used = set()
    results, _ = analyse(header, rows)
    for t, name, lo, hi, cnt, mi, mo in results:
        j = header.index(name)
        va = num(ra[j]) if len(ra) > j else None
        vb = num(rb[j]) if len(rb) > j else None
        if va is None or vb is None:
            continue
        wv = num(win[j])
        lv = num(lose[j])
        w_in = lo <= wv <= hi
        l_in = lo <= lv <= hi
        if l_in and not w_in:
            reasons.append({"column": name, "a": ra[j], "b": rb[j]})
            used.add(j)
            print("%s: %s vs %s -- the losing config sits in the range [%g, %g] "
                  "that averages bill %.4g vs %.4g elsewhere"
                  % (name, ra[j], rb[j], lo, hi, mi, mo))
    if not reasons:
        diffs = []
        for j in feats:
            if len(ra) <= j or len(rb) <= j:
                continue
            va, vb = num(ra[j]), num(rb[j])
            if va is None or vb is None or va == vb:
                continue
            diffs.append((abs(va - vb) / cols[j][1], j))
        diffs.sort(reverse=True)
        for _, j in diffs[:3]:
            reasons.append({"column": header[j], "a": ra[j], "b": rb[j]})
            print("%s differs: %s vs %s" % (header[j], ra[j], rb[j]))
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
