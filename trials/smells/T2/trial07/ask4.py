import sys
import json
import bisect
import heapq

from ask1 import load, num, GOALS, SMELL_FEATURES
from ask2 import to_num, is_missing


def run(path):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    gidx = [idx[g] for g in GOALS if g in idx]
    fidx = [idx[f] for f in SMELL_FEATURES if f in idx]
    nf = len(fidx)
    lo = [None] * nf
    hi = [None] * nf
    hist_x = []
    hist_y = []
    past_preds = []
    flagged = []
    k_nn = 10
    max_hist = 1500

    for k, r in enumerate(rows):
        x = [to_num(r[j]) if j < len(r) else None for j in fidx]
        # update ranges with features of current row (allowed: not goals)
        for c, v in enumerate(x):
            if v is None:
                continue
            if lo[c] is None or v < lo[c]:
                lo[c] = v
            if hi[c] is None or v > hi[c]:
                hi[c] = v
        scale = []
        for c in range(nf):
            if lo[c] is None or hi[c] is None or hi[c] <= lo[c]:
                scale.append(None)
            else:
                scale.append(hi[c] - lo[c])

        pred = None
        if len(hist_x) >= 10:
            cand = hist_x[-max_hist:]
            candy = hist_y[-max_hist:]
            ds = []
            for xi, yi in zip(cand, candy):
                s = 0.0
                n = 0
                for c in range(nf):
                    a = x[c]
                    b = xi[c]
                    sc = scale[c]
                    if a is None or b is None or sc is None:
                        continue
                    d = (a - b) / sc
                    s += d * d
                    n += 1
                dist = (s / n) ** 0.5 if n else 1e9
                ds.append((dist, yi))
            near = heapq.nsmallest(k_nn, ds, key=lambda t: t[0])
            w = 0.0
            tot = 0.0
            for d, y in near:
                ww = 1.0 / (d + 0.05)
                w += ww
                tot += ww * y
            pred = tot / w if w else 0.0

        if pred is not None and len(past_preds) >= 10:
            pos = bisect.bisect_left(past_preds, pred)
            frac_below = pos / len(past_preds)
            thr_ok = frac_below >= 0.75 and pred > 0
            if thr_ok and len(flagged) <= 0.25 * (k + 1):
                flagged.append(k)
        if pred is not None:
            bisect.insort(past_preds, pred)

        # now goals revealed
        vals = [r[j] if j < len(r) else "?" for j in gidx]
        if gidx and not any(is_missing(v) for v in vals):
            ys = [to_num(v) for v in vals]
            if all(v is not None for v in ys):
                hist_x.append(x)
                hist_y.append(sum(ys))
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    flagged = run(sys.argv[1])
    print("Flagged %d likely worst-offender methods as they arrived:" % len(flagged))
    print("rows: " + ", ".join(str(k) for k in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
