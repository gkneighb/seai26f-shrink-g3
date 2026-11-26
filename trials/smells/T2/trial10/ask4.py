import sys
import json
import bisect

from ask1 import load, num

POS = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
       "CC_method", "ATFD_method", "CFNAMM_method", "CINT_method"]
NEG = ["LAA_method", "FDP_method"]
COLS = POS + NEG
GOALS = ["Is_LM+", "Is_FE+"]


def goal_sum(r):
    s = 0.0
    for g in GOALS:
        v = num(r.get(g))
        if v:
            s += v
    return s


def run(rows):
    sorted_cols = {c: [] for c in COLS}
    st = {c: [0.0, 0.0, 0.0, 0.0, 0.0] for c in COLS}  # sx, sy, sxx, syy, sxy
    n_hist = 0
    scores = []
    flagged = []
    for i, r in enumerate(rows):
        pct = {}
        for c in COLS:
            v = num(r.get(c))
            sl = sorted_cols[c]
            if v is None or not sl:
                pct[c] = 0.5
            else:
                lo = bisect.bisect_left(sl, v)
                hi = bisect.bisect_right(sl, v)
                pct[c] = (lo + hi) / 2 / len(sl)
        # weights
        sc = 0.0
        for c in COLS:
            prior = 1.0 if c in POS else -1.0
            w = prior
            if n_hist >= 20:
                sx, sy, sxx, syy, sxy = st[c]
                n = n_hist
                vx = sxx - sx * sx / n
                vy = syy - sy * sy / n
                if vx > 1e-9 and vy > 1e-9:
                    corr = (sxy - sx * sy / n) / (vx * vy) ** 0.5
                    w = 0.5 * prior * 0.3 + corr
            sc += w * (pct[c] - 0.5)
        # decision
        flag = False
        if len(scores) >= 5:
            srt = sorted(scores)
            thr = srt[int(0.75 * len(srt))]
            flag = sc >= thr
        elif len(scores) < 5:
            flag = False
        if flag:
            flagged.append(i)
        scores.append(sc)
        # reveal goals, update
        y = goal_sum(r)
        for c in COLS:
            v = num(r.get(c))
            if v is None:
                x = 0.5
            else:
                x = pct[c]
                bisect.insort(sorted_cols[c], v)
            s = st[c]
            s[0] += x
            s[1] += y
            s[2] += x * x
            s[3] += y * y
            s[4] += x * y
        n_hist += 1
    return flagged


def main():
    rows = load(sys.argv[1])
    flagged = run(rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst offenders "
          f"(long method / feature envy), judged only from earlier rows:")
    print(", ".join(str(i) for i in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
