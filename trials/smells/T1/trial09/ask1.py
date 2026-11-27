import csv
import sys
import json


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    ignore = {h for h in header if h.endswith("X")}
    feats = [h for h in header if h not in goals and h not in ignore
             and h[:1].isupper()]
    # numeric feature stats
    cols = {}
    for h in feats:
        vals = [to_num(r[idx[h]]) if idx[h] < len(r) else None for r in rows]
        good = [v for v in vals if v is not None]
        if not good:
            continue
        lo, hi = min(good), max(good)
        cols[h] = (vals, lo, hi)

    # direct goal values
    gvals = []
    for r in rows:
        s = 0.0
        for g in goals:
            v = to_num(r[idx[g]]) if idx[g] < len(r) else None
            if v is None:
                v = 0.0
            s += v if g.endswith("+") else -v
        gvals.append(s)

    # heuristic smell score from features (size/complexity/coupling)
    key = ["LOC_method", "CYCLO_method", "CC_method", "ATFD_method",
           "FDP_method", "MAXNESTING_method", "NOLV_method",
           "CINT_method", "CDISP_method", "FANOUT_method", "LAA_method"]
    scores = []
    for i in range(len(rows)):
        s = 0.0
        for h in key:
            if h in cols:
                vals, lo, hi = cols[h]
                v = vals[i]
                if v is None or hi == lo:
                    continue
                n = (v - lo) / (hi - lo)
                if h == "LAA_method":
                    n = 1 - n
                s += n
        scores.append(s)
    return gvals, scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gvals, scores = score_rows(header, rows)
    order = sorted(range(len(rows)),
                   key=lambda i: (-gvals[i], -scores[i], i))
    top = order[:5]
    print("Smelliest methods (by labelled smells, then size/complexity/coupling score):")
    for i in top:
        print(f"row {i}: goal_sum={gvals[i]:.0f} heuristic={scores[i]:.3f}")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
