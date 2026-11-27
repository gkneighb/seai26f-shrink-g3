import csv
import json
import sys

# Higher value = more smelly (Long Method / Feature Envy indicators)
HIGH = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
        "ATFD_method", "FDP_method", "FANOUT_method", "CINT_method", "CM_method"]
# Lower value = more smelly (low locality of attribute access)
LOW = ["LAA_method"]


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def percentile_ranks(vals):
    idx = [i for i, v in enumerate(vals) if v is not None]
    idx.sort(key=lambda i: vals[i])
    out = [0.5] * len(vals)
    n = len(idx)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        p = ((i + j) / 2) / max(n - 1, 1)
        for k in range(i, j + 1):
            out[idx[k]] = p
        i = j + 1
    return out


def score_rows(header, rows):
    # Goal columns (trailing + or -) are never read.
    col = {h: i for i, h in enumerate(header)}
    scores = [0.0] * len(rows)
    for names, sign in ((HIGH, 1), (LOW, -1)):
        for name in names:
            if name not in col:
                continue
            c = col[name]
            vals = [num(r[c]) if c < len(r) else None for r in rows]
            pr = percentile_ranks(vals)
            for i, p in enumerate(pr):
                scores[i] += p if sign > 0 else (1 - p)
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        try:
            sel = [int(x) for x in sys.argv[2:]]
            cand = [i for i in sel if 0 <= i < len(rows)]
        except ValueError:
            pass
    cand.sort(key=lambda i: -scores[i])
    picks = cand[:12]
    print("Recommended 12 methods to deep-review (row numbers, worst first),")
    print("ranked by size/complexity/foreign-data-access/low-locality indicators:")
    for i in picks:
        print(f"  row {i}: score {scores[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
