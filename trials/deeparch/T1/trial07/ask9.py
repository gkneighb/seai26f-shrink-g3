import csv
import sys
import json
import math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def is_missing(v):
    return v is None or v.strip() in ("?", "")


def fnum(v):
    try:
        return float(v)
    except Exception:
        return None


def analyse(header, rows):
    gi = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")][-1]
    feats = [i for i, h in enumerate(header)
             if i != gi and not h.endswith("X")]
    idx = []
    y = []
    for n, r in enumerate(rows):
        if len(r) <= gi:
            continue
        v = fnum(r[gi]) if not is_missing(r[gi]) else None
        if v is None or math.isnan(v):
            continue
        idx.append(n)
        y.append(v)
    if all(v > 0 for v in y):
        y = [math.log(v) for v in y]
    N = len(y)
    mu = sum(y) / N
    res = [v - mu for v in y]

    # categorical levels
    cats = {}
    nums = {}
    for c in feats:
        cats[c] = [rows[n][c].strip() if c < len(rows[n]) else "?" for n in idx]
        vals = [fnum(v) if v != "?" else None for v in cats[c]]
        if all(v is not None for v in vals):
            nums[c] = vals
    cat_eff = {c: [0.0] * N for c in feats}
    lin_eff = {c: [0.0] * N for c in nums}

    for _ in range(30):
        for c in feats:
            cur = cat_eff[c]
            part = [res[i] + cur[i] for i in range(N)]
            s = {}
            k = {}
            for i in range(N):
                s[cats[c][i]] = s.get(cats[c][i], 0) + part[i]
                k[cats[c][i]] = k.get(cats[c][i], 0) + 1
            m = {l: s[l] / (k[l] + 1.0) for l in s}
            new = [m[cats[c][i]] for i in range(N)]
            for i in range(N):
                res[i] += cur[i] - new[i]
            cat_eff[c] = new
        for c in nums:
            cur = lin_eff[c]
            x = nums[c]
            mx = sum(x) / N
            xs = [v - mx for v in x]
            part = [res[i] + cur[i] for i in range(N)]
            sxx = sum(v * v for v in xs)
            b = sum(xs[i] * part[i] for i in range(N)) / sxx if sxx > 0 else 0.0
            new = [b * xs[i] for i in range(N)]
            for i in range(N):
                res[i] += cur[i] - new[i]
            lin_eff[c] = new

    srt = sorted(abs(r) for r in res)
    mad = srt[N // 2] or 1e-12
    scores = [abs(r) / (1.4826 * mad) for r in res]
    order = sorted(range(N), key=lambda i: -scores[i])
    return idx, y, res, scores, order


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx, y, res, scores, order = analyse(header, rows)
    top = [idx[i] for i in order[:5]]
    print("Rows whose bill fits their settings worst (residual of an additive model, robust z-score):")
    for i in order[:10]:
        print("row %d: bill=%s residual=%.4f score=%.2f" %
              (idx[i], rows[idx[i]][-1], res[i], scores[i]))
    if len(sys.argv) > 2:
        pos = {idx[i]: i for i in range(len(idx))}
        for a in sys.argv[2:]:
            try:
                r = int(a)
            except ValueError:
                continue
            if r in pos:
                print("requested row %d: score=%.2f" % (r, scores[pos[r]]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
