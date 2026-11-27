import csv
import json
import sys

FEATURES = {
    "LOC_method": 1, "CYCLO_method": 1, "ATFD_method": 1, "FDP_method": 1,
    "NOLV_method": 1, "MAXNESTING_method": 1, "CINT_method": 1,
    "FANOUT_method": 1, "CFNAMM_method": 1, "CDISP_method": 0.5,
    "LAA_method": -1, "NOP_method": 0.5, "CM_method": 0.5,
}


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def percentile_ranks(vals):
    idx = [i for i, v in enumerate(vals) if v is not None]
    idx.sort(key=lambda i: vals[i])
    n = len(idx)
    out = [0.5] * len(vals)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        r = ((i + j) / 2) / max(n - 1, 1)
        for k in range(i, j + 1):
            out[idx[k]] = r
        i = j + 1
    return out


def score_rows(header, rows):
    scores = [0.0] * len(rows)
    for name, w in FEATURES.items():
        if name not in header:
            continue
        c = header.index(name)
        vals = [to_num(r[c]) if c < len(r) else None for r in rows]
        pr = percentile_ranks(vals)
        for i, p in enumerate(pr):
            scores[i] += w * p if w > 0 else -w * (1 - p)
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    picks = order[:12]
    print("Recommended methods to deep-review (row numbers, worst first), "
          "ranked by size, complexity, foreign data access and low locality:")
    for i in picks:
        print(f"row {i}: score {scores[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
