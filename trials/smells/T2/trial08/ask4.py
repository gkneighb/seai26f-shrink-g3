import sys
import json
import math

from ask1 import load, num
from ask2 import prepare, goal_vals


def heuristic(row, idx):
    s = 0.0
    for i in idx:
        v = num(row[i]) if i < len(row) else None
        if v is not None and v > 0:
            s += math.log1p(v)
    return s


def run(header, rows):
    goals, feats = prepare(header, rows)
    names = {"LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
             "MAXNESTING_method", "CC_method", "CM_method", "NOLV_method",
             "FANOUT_method", "CINT_method", "CDISP_method", "NOP_method",
             "CFNAMM_method", "CLNAMM_method", "LAA_method"}
    hidx = [i for i in feats if header[i] in names]
    maxes = [1e-9] * len(feats)
    hist = []      # (logvec, goalsum)
    scores = []
    flagged = []
    k = 9
    for n, r in enumerate(rows):
        vec = []
        for i in feats:
            x = num(r[i]) if i < len(r) else None
            vec.append(math.log1p(max(x, 0.0)) if x is not None else 0.0)
        h = heuristic(r, hidx)
        if len(hist) >= 12:
            ds = []
            for tv, gs in hist:
                d = 0.0
                for a, b, m in zip(vec, tv, maxes):
                    d += ((a - b) / m) ** 2
                ds.append((math.sqrt(d), gs))
            ds.sort(key=lambda t: t[0])
            ds = ds[:k]
            tot = sum(1 / (d + 1e-3) for d, _ in ds)
            p = sum(g / (d + 1e-3) for d, g in ds) / tot
            sc = p + 0.01 * h
        else:
            sc = h
        if len(scores) >= 4:
            less = sum(1 for s in scores if s < sc)
            eq = sum(1 for s in scores if s == sc)
            frac = (less + 0.5 * eq) / len(scores)
            if frac >= 0.75 and len(flagged) < 0.25 * (n + 1) + 1:
                flagged.append(n)
        scores.append(sc)
        # now goals become known
        gv = goal_vals(r, goals)
        if all(x is not None for x in gv):
            hist.append((vec, sum(gv)))
            for j, a in enumerate(vec):
                if a > maxes[j]:
                    maxes[j] = a
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely "
          f"worst offenders (long method / feature envy): {flagged}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
