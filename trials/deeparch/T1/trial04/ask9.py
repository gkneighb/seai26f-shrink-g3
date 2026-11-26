import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    goal = None
    feats = []
    for i, h in enumerate(header):
        h = h.strip()
        if not h:
            continue
        if h[-1] == "X":
            continue
        if h[-1] in "+-":
            if goal is None:
                goal = i
            continue
        feats.append(i)
    return goal, feats


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def score_rows(header, rows):
    gi, feats = roles(header)
    idx = []
    y = []
    for n, r in enumerate(rows):
        if gi >= len(r):
            continue
        v = r[gi].strip()
        if v == "?" or v == "":
            continue
        try:
            val = float(v)
        except ValueError:
            continue
        idx.append(n)
        y.append(val)
    if len(y) < 3:
        return {}, gi
    if min(y) > 0:
        m = sum(y) / len(y)
        sd = math.sqrt(sum((a - m) ** 2 for a in y) / len(y)) or 1.0
        skew = sum(((a - m) / sd) ** 3 for a in y) / len(y)
        if skew > 1:
            y = [math.log(a) for a in y]
    N = len(y)
    levels = {}
    for f in feats:
        col = []
        for n in idx:
            r = rows[n]
            v = r[f].strip() if f < len(r) else "?"
            col.append(None if v == "?" or v == "" else v)
        levels[f] = col
    eff = {f: {} for f in feats}
    w = [1.0] * N
    k = 2.0
    mu = sum(y) / N
    res = [a - mu for a in y]
    for it in range(25):
        wsum = sum(w)
        mu = sum(w[i] * (y[i] - sum(eff[f].get(levels[f][i], 0.0) for f in feats))
                 for i in range(N)) / wsum
        for f in feats:
            col = levels[f]
            sums = {}
            cnt = {}
            for i in range(N):
                lv = col[i]
                if lv is None:
                    continue
                other = sum(eff[g].get(levels[g][i], 0.0) for g in feats if g != f)
                r = y[i] - mu - other
                sums[lv] = sums.get(lv, 0.0) + w[i] * r
                cnt[lv] = cnt.get(lv, 0.0) + w[i]
            eff[f] = {lv: sums[lv] / (cnt[lv] + k) for lv in sums}
        res = [y[i] - mu - sum(eff[f].get(levels[f][i], 0.0) for f in feats)
               for i in range(N)]
        mad = median([abs(a - median(res)) for a in res]) * 1.4826 or 1e-9
        c = 1.5 * mad
        w = [1.0 if abs(a) <= c else c / abs(a) for a in res]
    med = median(res)
    mad = median([abs(a - med) for a in res]) * 1.4826 or 1e-9
    out = {}
    for i, n in enumerate(idx):
        out[n] = (res[i] - med) / mad
    return out, gi


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores, gi = score_rows(header, rows)
    order = sorted(scores, key=lambda n: -abs(scores[n]))
    top = order[:5]
    print("Rows whose bill is most out of line with what their settings predict")
    print("(additive robust model of settings -> bill; z = robust residual score):")
    for n in top:
        b = rows[n][gi]
        direction = "higher" if scores[n] > 0 else "lower"
        print("row %d: bill %s, z=%.2f (%s than expected)" % (n, b, scores[n], direction))
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for n in extra:
        if n in scores:
            print("requested row %d: z=%.2f" % (n, scores[n]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
