import sys
import json
import statistics

from ask1 import to_num
from ask2 import build, column_info, predict


def fmt(v):
    return int(v) if float(v).is_integer() else v


def run(path, row):
    header, rows, gi, feats = build(path)
    feats = [k for k in feats if not header[k].endswith("X")]
    info = column_info(rows, feats)
    known = [(i, to_num(r[gi])) for i, r in enumerate(rows)
             if gi < len(r) and to_num(r[gi]) is not None]
    if not known or not (0 <= row < len(rows)):
        print("Cannot analyse this row.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    median = statistics.median([v for _, v in known])
    train = [(rows[j], v) for j, v in known if j != row]
    fb = median
    base = list(rows[row])
    own = to_num(base[gi]) if gi < len(base) else None
    cur = own if own is not None else predict(base, train, feats, info, fb)
    print("Row %d: bill %.6g%s; typical (median) bill %.6g"
          % (row, cur, "" if own is not None else " (estimated)", median))
    if cur < median:
        print("This config is already under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    cols = [k for k in feats if info[k][0] == "num" and to_num(base[k]) is not None]
    cand = {}
    for k in cols:
        vals = sorted({to_num(r[k]) for r in rows
                       if k < len(r) and to_num(r[k]) is not None})
        if len(vals) > 40:
            step = (len(vals) - 1) / 39.0
            vals = sorted({vals[int(round(i * step))] for i in range(40)})
        cand[k] = [v for v in vals if v != to_num(base[k])]

    def pred_with(changes):
        t = list(base)
        for k, v in changes.items():
            t[k] = repr(v)
        return predict(t, train, feats, info, fb)

    def cost(changes):
        return sum(abs(v - to_num(base[k])) / info[k][2] for k, v in changes.items())

    singles = []
    per_col = {}
    for k in cols:
        res = []
        for v in cand[k]:
            p = pred_with({k: v})
            res.append((p, v))
        per_col[k] = res
        for p, v in res:
            if p < median:
                singles.append((cost({k: v}), p, k, v))
    best = None
    if singles:
        singles.sort()
        c, p, k, v = singles[0]
        best = ({k: v}, p)
    else:
        # pairs of columns, using the most promising values of each
        top = {}
        for k in cols:
            res = sorted(per_col[k])[:5]
            top[k] = [v for _, v in res]
        pairs = []
        for a in range(len(cols)):
            for b in range(a + 1, len(cols)):
                ka, kb = cols[a], cols[b]
                for va in top[ka]:
                    for vb in top[kb]:
                        ch = {ka: va, kb: vb}
                        p = pred_with(ch)
                        if p < median:
                            pairs.append((cost(ch), p, ch))
        if pairs:
            pairs.sort(key=lambda x: (x[0], x[1]))
            best = (pairs[0][2], pairs[0][1])
        else:
            # fall back to the single change with the lowest predicted bill
            allres = [(p, k, v) for k in cols for p, v in per_col[k]]
            if allres:
                p, k, v = min(allres)
                best = ({k: v}, p)

    if best is None:
        print("No knob change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ch, p = best
    out = {}
    for k, v in ch.items():
        out[header[k]] = fmt(v)
        print("Change %s from %s to %s" % (header[k], base[k].strip(), fmt(v)))
    print("Predicted bill after change: %.6g (%s typical %.6g)"
          % (p, "under" if p < median else "NOT under", median))
    print("RESULT " + json.dumps({"changes": out}))


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    run(sys.argv[1], int(sys.argv[2]))


if __name__ == "__main__":
    main()
