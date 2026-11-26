import csv
import json
import sys


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def percentile_ranks(vals):
    idx = [i for i, v in enumerate(vals) if v is not None]
    idx.sort(key=lambda i: vals[i])
    n = len(idx)
    out = [0.0] * len(vals)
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


def main(path, k=12):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, data = rows[0], rows[1:]
    # (column, weight): goal columns are never used
    feats = [("LOC_method", 1.5), ("CYCLO_method", 1), ("CC_method", 0.5),
             ("MAXNESTING_method", 1), ("NOLV_method", 0.7),
             ("ATFD_method", 1.5), ("CFNAMM_method", 0.7),
             ("CINT_method", 0.5), ("FANOUT_method", 0.5),
             ("LAA_method", -1.0), ("FDP_method", -0.3)]
    score = [0.0] * len(data)
    for name, w in feats:
        if name not in header:
            continue
        c = header.index(name)
        vals = [to_num(r[c]) if c < len(r) else None for r in data]
        pr = percentile_ranks(vals)
        for i, p in enumerate(pr):
            if vals[i] is None:
                continue
            score[i] += w * p if w > 0 else (-w) * (1 - p)
    order = sorted(range(len(data)), key=lambda i: -score[i])
    picks = order[:k]
    print("Recommended methods to deep-review (row numbers, worst first), "
          "ranked by a size/complexity/foreign-data-access heuristic "
          "without looking at any labels:")
    for i in picks:
        print(f"row {i}: score {score[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
