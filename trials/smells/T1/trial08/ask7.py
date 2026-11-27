import csv
import sys
import json

FEATURES = [
    ("LOC_method", 1), ("CYCLO_method", 1), ("MAXNESTING_method", 1),
    ("NOLV_method", 1), ("ATFD_method", 1), ("FDP_method", 1),
    ("FANOUT_method", 1), ("CFNAMM_method", 1), ("CINT_method", 1),
    ("LAA_method", -1),
]


def to_num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def percentile_ranks(values):
    idx = [(v, i) for i, v in enumerate(values) if v is not None]
    idx.sort()
    n = len(idx)
    out = [0.5] * len(values)
    pos = 0
    while pos < n:
        end = pos
        while end + 1 < n and idx[end + 1][0] == idx[pos][0]:
            end += 1
        r = (pos + end) / 2 / max(n - 1, 1)
        for k in range(pos, end + 1):
            out[idx[k][1]] = r
        pos = end + 1
    return out


def score_rows(rows):
    scores = [0.0] * len(rows)
    for name, sign in FEATURES:
        if not rows or name not in rows[0]:
            continue
        vals = [to_num(r.get(name)) for r in rows]
        pr = percentile_ranks(vals)
        for i, p in enumerate(pr):
            scores[i] += p if sign > 0 else 1 - p
    return scores


def main():
    rows = load(sys.argv[1])
    scores = score_rows(rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    picks = order[:12]
    print("Recommended methods to deep-review (row numbers, worst first), ranked by a "
          "Long Method / Feature Envy heuristic (size, complexity, nesting, foreign data access, "
          "low locality of attribute access):")
    for i in picks:
        print(f"row {i}: score {scores[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
