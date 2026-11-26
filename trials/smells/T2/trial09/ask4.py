import sys
import json
import math

from ask1 import load, to_num


def feature_cols(header):
    return [h for h in header
            if h[:1].isupper() and not h.endswith("+") and not h.endswith("-")
            and not h.endswith("X")]


def row_vec(r, idx, feats):
    vec = []
    for h in feats:
        v = to_num(r[idx[h]]) if idx[h] < len(r) else None
        if v is None or math.isnan(v) or math.isinf(v):
            v = 0.0
        vec.append(math.copysign(math.log1p(abs(v)), v))
    return vec


def quantile(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))]


def stream(header, rows, k=10, warm=10):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    feats = feature_cols(header)
    nf = len(feats)
    lo = [float("inf")] * nf
    hi = [float("-inf")] * nf
    hist = []        # (vec, score) for labeled rows
    preds = []       # past predictions
    flagged = []
    loc_i = feats.index("LOC_method") if "LOC_method" in feats else None
    locs = []
    for n, r in enumerate(rows):
        vec = row_vec(r, idx, feats)
        pred = None
        flag = False
        if len(hist) >= warm:
            spans = [(hi[j] - lo[j]) or 1.0 for j in range(nf)]
            d = []
            for v, s in hist:
                dd = 0.0
                for j in range(nf):
                    t = (vec[j] - v[j]) / spans[j]
                    dd += t * t
                d.append((dd, s))
            d.sort(key=lambda p: p[0])
            near = d[:k]
            wsum = 0.0
            tot = 0.0
            for dd, s in near:
                w = 1.0 / (math.sqrt(dd) + 1e-3)
                wsum += w
                tot += w * s
            pred = tot / wsum
            if len(preds) >= warm:
                thr = quantile(preds, 0.75)
                flag = pred > 0 and pred >= thr
            preds.append(pred)
        elif loc_i is not None and len(locs) >= 4:
            flag = vec[loc_i] >= quantile(locs, 0.75)
        if flag:
            flagged.append(n)
        if loc_i is not None:
            locs.append(vec[loc_i])
        # reveal goals after decision
        gv = [to_num(r[idx[g]]) if idx[g] < len(r) else None for g in goals]
        if goals and any(v is not None for v in gv):
            score = sum(v for v in gv if v)
            hist.append((vec, score))
        for j in range(nf):
            if vec[j] < lo[j]:
                lo[j] = vec[j]
            if vec[j] > hi[j]:
                hi[j] = vec[j]
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    flagged = stream(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst "
          "offenders (predicted from earlier rows only):")
    print(", ".join(str(x) for x in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
