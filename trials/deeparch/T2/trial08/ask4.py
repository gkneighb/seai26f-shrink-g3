import json
import math
import sys

from ask1 import load, to_num
from ask2 import goal_cols, feature_cols


def stream_flags(header, rows, k=5, warmup=10, q=0.25):
    goals = goal_cols(header)
    feats = feature_cols(header, goals)
    g = goals[0]
    nf = len(feats)
    hist_x = []
    hist_y = []
    s1 = [0.0] * nf
    s2 = [0.0] * nf
    cnt = [0] * nf
    flagged = []
    for i, r in enumerate(rows):
        x = [to_num(r[c]) if c < len(r) else None for c in feats]
        if len(hist_y) >= warmup:
            means, stds = [], []
            for j in range(nf):
                if cnt[j] > 0:
                    m = s1[j] / cnt[j]
                    v = max(s2[j] / cnt[j] - m * m, 0.0)
                    s = math.sqrt(v) or 1.0
                else:
                    m, s = 0.0, 1.0
                means.append(m)
                stds.append(s)

            def norm(v):
                return [((a if a is not None else means[j]) - means[j]) / stds[j]
                        for j, a in enumerate(v)]
            xn = norm(x)
            d = []
            for hx, hy in zip(hist_x, hist_y):
                hn = norm(hx)
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(xn, hn)))
                d.append((dist, hy))
            d.sort(key=lambda p: p[0])
            nb = d[:k]
            ws = [1.0 / (dd + 1e-6) for dd, _ in nb]
            pred = sum(w * y for w, (_, y) in zip(ws, nb)) / sum(ws)
            sy = sorted(hist_y)
            thr = sy[int(q * (len(sy) - 1))]
            if pred <= thr:
                flagged.append(i)
        # reveal goal after decision
        y = to_num(r[g]) if g < len(r) else None
        if y is not None:
            hist_x.append(x)
            hist_y.append(y)
            for j, a in enumerate(x):
                if a is not None:
                    s1[j] += a
                    s2[j] += a * a
                    cnt[j] += 1
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = stream_flags(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} configs as likely cheap "
          f"(predicted from earlier rows only):")
    print("  " + ", ".join(str(i) for i in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
