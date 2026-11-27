import sys
import json
from ask1 import load, num
from ask2 import val, is_missing


def run(header, rows):
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    idx = {h: i for i, h in enumerate(header)}
    key = [idx[k] for k in ("LOC_method", "CYCLO_method", "ATFD_method", "CC_method")
           if k in idx]
    nf = len(feats)
    lo = [float("inf")] * nf
    hi = [float("-inf")] * nf
    seen_X = []
    seen_y = []
    hist_pred = []
    flagged = []
    k = 7
    for n, r in enumerate(rows):
        x = [val(r[i]) if i < len(r) and not is_missing(r[i]) else 0.0 for i in feats]
        for j in range(nf):
            if x[j] < lo[j]:
                lo[j] = x[j]
            if x[j] > hi[j]:
                hi[j] = x[j]
        sc = [(hi[j] - lo[j]) or 1.0 for j in range(nf)]
        if len(seen_X) < 12:
            # heuristic warm-up: size/complexity relative to range
            kj = [feats.index(i) for i in key if i in feats]
            pred = sum((x[j] - lo[j]) / sc[j] for j in kj) / max(1, len(kj))
            mode = "h"
        else:
            d = []
            for m, sx in enumerate(seen_X):
                s = 0.0
                for j in range(nf):
                    t = (x[j] - sx[j]) / sc[j]
                    s += t * t
                d.append((s, m))
            d.sort()
            w = tot = 0.0
            for s, m in d[:k]:
                wt = 1.0 / (1e-6 + s ** 0.5)
                w += wt * seen_y[m]
                tot += wt
            pred = w / tot if tot else 0.0
            mode = "k"
        if mode == "k":
            hp = sorted(hist_pred)
            cut = hp[int(len(hp) * 0.75)] if hp else 0.0
            if pred > 0 and pred >= cut:
                flagged.append(n)
            hist_pred.append(pred)
        else:
            # warm-up: flag only clearly large methods
            if pred >= 0.5:
                flagged.append(n)
        # goals revealed after decision
        y = 0.0
        for g in goals:
            if g < len(r) and not is_missing(r[g]):
                y += val(r[g])
        seen_X.append(x)
        seen_y.append(y)
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst offenders:")
    print(", ".join(str(n) for n in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
