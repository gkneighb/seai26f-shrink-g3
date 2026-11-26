import sys
import csv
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
    feats = [h for h in header if h not in goals and h not in ignore and h[:1].isupper()]
    # goal values
    gcols = [(idx[g], 1 if g.endswith("+") else -1) for g in goals]
    # feature stats for a fallback heuristic
    cols = {}
    for h in feats:
        vals = [to_num(r[idx[h]]) for r in rows if idx[h] < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            cols[h] = (min(vals), max(vals))
    scores = []
    for n, r in enumerate(rows):
        s = 0.0
        for i, w in gcols:
            v = to_num(r[i]) if i < len(r) else None
            if v is not None:
                s += w * v
        # tie-break by complexity-related metrics (normalised)
        t = 0.0
        for h in ("LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
                  "MAXNESTING_method", "CC_method", "CM_method", "NOLV_method"):
            if h in cols:
                lo, hi = cols[h]
                v = to_num(r[idx[h]])
                if v is not None and hi > lo:
                    t += (v - lo) / (hi - lo)
        scores.append((s, t, n))
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    ranked = sorted(scores, key=lambda x: (-x[0], -x[1], x[2]))
    top = ranked[:5]
    print("Smelliest methods (row number, smell goals sum, complexity tie-break score):")
    for s, t, n in top:
        print(f"row {n}: smells={s:g} complexity={t:.3f}")
    print("RESULT " + json.dumps({"best": [n for _, _, n in top]}))


if __name__ == "__main__":
    main()
