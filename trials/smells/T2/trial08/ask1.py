import csv
import json
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def score_rows(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    # column stats for feature normalisation
    cols = {}
    for i in feats:
        vals = [num(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            cols[i] = (min(vals), max(vals))
    # smell-related features: size/complexity/coupling
    names = {"LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
             "MAXNESTING_method", "CC_method", "CM_method", "NOLV_method",
             "FANOUT_method", "CINT_method", "CDISP_method", "NOP_method",
             "CFNAMM_method", "CLNAMM_method"}
    use = [i for i in cols if header[i] in names]
    scores = []
    for n, r in enumerate(rows):
        s = 0.0
        for g in goals:
            v = num(r[g]) if g < len(r) else None
            if v:
                s += 10 * v
        for i in use:
            v = num(r[i]) if i < len(r) else None
            if v is None:
                continue
            lo, hi = cols[i]
            if hi > lo:
                s += (v - lo) / (hi - lo)
        scores.append((s, n))
    scores.sort(key=lambda t: (-t[0], t[1]))
    return scores, goals


def main():
    header, rows = load(sys.argv[1])
    scores, goals = score_rows(header, rows)
    top = scores[:5]
    print("Smelliest methods (row numbers, score); rows flagged LM+/FE+ rank first, "
          "ties broken by size/complexity/coupling metrics:")
    for s, n in top:
        flags = [header[g] for g in goals
                 if g < len(rows[n]) and num(rows[n][g])]
        print(f"row {n}: score {s:.2f} flags {flags}")
    print("RESULT " + json.dumps({"best": [n for _, n in top]}))


if __name__ == "__main__":
    main()
