import sys
import json
import bisect

from ask1 import load, num
from ask2 import feature_columns, GOALS

POS = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
       "ATFD_method", "FANOUT_method", "CINT_method", "CFNAMM_method", "NOP_method"]
NEG = ["LAA_method"]
K = 15
WARM = 20


def quantile(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))]


def run(path):
    header, rows = load(path)
    col = {h: i for i, h in enumerate(header)}
    cols = feature_columns(header)
    pos_j = [j for j, c in enumerate(cols) if header[c] in POS]
    neg_j = [j for j, c in enumerate(cols) if header[c] in NEG]
    gidx = [col[g] for g in GOALS if g in col]
    sorted_cols = [[] for _ in cols]
    hist_f, hist_s, hist_h, hist_p = [], [], [], []
    flagged = []
    for k, r in enumerate(rows):
        vals = [num(r[c]) if c < len(r) else None for c in cols]
        f = []
        for j, v in enumerate(vals):
            sl = sorted_cols[j]
            if v is None or not sl:
                f.append(0.5)
            else:
                lo = bisect.bisect_left(sl, v)
                hi = bisect.bisect_right(sl, v)
                f.append(((lo + hi) / 2) / len(sl))
        parts = [f[j] for j in pos_j] + [1 - f[j] for j in neg_j]
        h = sum(parts) / len(parts) if parts else 0.5
        n = len(hist_f)
        use_knn = n >= WARM and any(s > 0 for s in hist_s)
        if use_knn:
            d = []
            for fl, s in zip(hist_f, hist_s):
                d.append((sum(abs(a - b) for a, b in zip(f, fl)), s))
            d.sort(key=lambda x: x[0])
            near = d[:K]
            ws = sum(1.0 / (x + 1e-6) for x, _ in near)
            pred = sum(s / (x + 1e-6) for x, s in near) / ws + 0.3 * h
            thr = quantile(hist_p, 0.75)
        else:
            pred = h
            thr = quantile(hist_h, 0.75) if n >= 4 else float("inf")
        if n >= 4 and pred >= thr:
            flagged.append(k)
        # reveal goals
        s = 0.0
        for gi in gidx:
            v = num(r[gi]) if gi < len(r) else None
            s += v or 0.0
        hist_f.append(f)
        hist_s.append(s)
        hist_h.append(h)
        hist_p.append(pred + (0 if use_knn else 0))
        for j, v in enumerate(vals):
            if v is not None:
                bisect.insort(sorted_cols[j], v)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print(f"Flagged {len(flagged)} worst-offender methods as they arrived (rows from 0):")
    print(", ".join(str(x) for x in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
