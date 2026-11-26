import sys, json
from ezr import csv

FEATS = {"LOC_method": 1.0, "CYCLO_method": 1.0, "ATFD_method": 1.5,
         "MAXNESTING_method": 0.7, "NOLV_method": 0.5, "FDP_method": 0.7,
         "CINT_method": 0.5, "FANOUT_method": 0.4, "CFNAMM_method": 0.4}


def num(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def pick(path, cands=None, k=12):
    it = csv(path)
    names = next(it)
    rows = list(it)
    idx = [(names.index(n), w) for n, w in FEATS.items() if n in names]
    n = len(rows)
    cand = list(range(n)) if not cands else [c for c in cands if 0 <= c < n]
    score = {i: 0.0 for i in cand}
    for j, w in idx:
        vals = sorted(num(rows[i][j]) for i in cand if num(rows[i][j]) is not None)
        if not vals:
            continue
        m = len(vals)
        import bisect
        for i in cand:
            v = num(rows[i][j])
            if v is None:
                continue
            lo = bisect.bisect_left(vals, v)
            hi = bisect.bisect_right(vals, v)
            score[i] += w * ((lo + hi) / 2) / m
    return sorted(cand, key=lambda i: (-score[i], i))[:k]


def main():
    cands = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
    picks = pick(sys.argv[1], cands)
    print("Twelve methods to deep-review (row numbers, worst suspected first),")
    print("ranked from code metrics only, no goal values were looked at:")
    print(" %s" % picks)
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
