import csv
import json
import sys

FEATURES = {
    "LOC_method": 1, "CYCLO_method": 1, "MAXNESTING_method": 1,
    "NOLV_method": 1, "ATFD_method": 1, "FANOUT_method": 1,
    "CINT_method": 1, "CM_method": 1, "FDP_method": 1,
    "CFNAMM_method": 1, "NOAV_method": 1, "LAA_method": -1,
}


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def percentile_ranks(vals):
    # average-rank percentile; missing -> 0.5 (neutral)
    idx = [i for i, v in enumerate(vals) if v is not None]
    idx.sort(key=lambda i: vals[i])
    out = [0.5] * len(vals)
    n = len(idx)
    if n < 2:
        return out
    pos = 0
    while pos < n:
        end = pos
        while end + 1 < n and vals[idx[end + 1]] == vals[idx[pos]]:
            end += 1
        r = (pos + end) / 2 / (n - 1)
        for k in range(pos, end + 1):
            out[idx[k]] = r
        pos = end + 1
    return out


def score_rows(header, rows):
    scores = [0.0] * len(rows)
    for name, sign in FEATURES.items():
        if name not in header:
            continue
        c = header.index(name)
        vals = [to_num(r[c]) if c < len(r) else None for r in rows]
        pr = percentile_ranks(vals)
        for i, p in enumerate(pr):
            scores[i] += p if sign > 0 else (1 - p)
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < len(rows):
                    sel.append(int(t))
        if sel:
            cand = sel
    scores = score_rows(header, rows)
    ranked = sorted(cand, key=lambda i: (-scores[i], i))
    picks = ranked[:12]
    print("Review these methods (row numbers, best first), ranked by a size/complexity/coupling "
          "heuristic (long method + feature envy indicators); no goal values were inspected:")
    for i in picks:
        print(f"  row {i}: score {scores[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
