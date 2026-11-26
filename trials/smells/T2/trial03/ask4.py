import sys
import math
import json

from ask1 import load, num
from ask2 import feature_columns, GOALS


def run(header, rows, k=7, warm=10):
    col = {h: i for i, h in enumerate(header)}
    feats = feature_columns(header)
    gi = [col[g] for g in GOALS if g in col]
    loc_i = col.get("LOC_method")
    nf = len(feats)
    s1 = [0.0] * nf
    s2 = [0.0] * nf
    cnt = [0] * nf
    hist = []   # (raw vector, label sum)
    scores = []
    flagged = []
    for r, row in enumerate(rows):
        raw = []
        for i in feats:
            v = num(row[i]) if i < len(row) else None
            raw.append(v)
        means, sds = [], []
        for j in range(nf):
            if cnt[j]:
                m = s1[j] / cnt[j]
                sd = math.sqrt(max(s2[j] / cnt[j] - m * m, 0.0)) or 1.0
            else:
                m, sd = 0.0, 1.0
            means.append(m)
            sds.append(sd)
        vec = [0.0 if v is None else (v - means[j]) / sds[j] for j, v in enumerate(raw)]
        score = 0.0
        if hist:
            d = []
            for hv, y in hist:
                dist = 0.0
                for j in range(nf):
                    h = hv[j]
                    x = 0.0 if h is None else (h - means[j]) / sds[j]
                    dist += (vec[j] - x) ** 2
                d.append((math.sqrt(dist), y))
            d.sort(key=lambda t: t[0])
            near = d[:k]
            w = [1.0 / (a + 1e-6) for a, _ in near]
            score = sum(wi * y for wi, (_, y) in zip(w, near)) / sum(w)
        loc = num(row[loc_i]) if loc_i is not None and loc_i < len(row) else None
        score += 0.05 * min(1.0, (loc or 0.0) / 100.0)
        if len(scores) >= warm:
            srt = sorted(scores)
            thr = srt[int(0.75 * (len(srt) - 1))]
            if score >= thr and score > 0.05:
                flagged.append(r)
        scores.append(score)
        # now reveal goals
        ys = []
        for i in gi:
            v = num(row[i]) if i < len(row) else None
            ys.append(v)
        if ys and all(v is not None for v in ys):
            hist.append((raw, sum(ys)))
        for j, v in enumerate(raw):
            if v is not None:
                s1[j] += v
                s2[j] += v * v
                cnt[j] += 1
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst offenders "
          "(predicted from earlier rows only):")
    print(", ".join(str(r) for r in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
