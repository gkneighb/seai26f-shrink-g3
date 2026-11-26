import csv
import json
import sys


def to_num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def percentiles(vals):
    """Percentile rank in [0,1] for each value; None (missing) -> 0."""
    idx = [(v, i) for i, v in enumerate(vals) if v is not None]
    idx.sort()
    n = len(idx)
    out = [0.0] * len(vals)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and idx[j + 1][0] == idx[i][0]:
            j += 1
        r = ((i + j) / 2) / max(n - 1, 1)
        for k in range(i, j + 1):
            out[idx[k][1]] = r
        i = j + 1
    return out


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def score_rows(header, rows):
    col = {h: i for i, h in enumerate(header)}

    def column(name):
        i = col.get(name)
        if i is None:
            return [None] * len(rows)
        return [to_num(r[i]) if i < len(r) else None for r in rows]

    def pct(name, invert=False):
        p = percentiles(column(name))
        return [1 - x for x in p] if invert else p

    lm_parts = [pct(n) for n in ("LOC_method", "CYCLO_method", "MAXNESTING_method",
                                 "NOLV_method", "CM_method")]
    fe_parts = [pct("ATFD_method"), pct("FDP_method"), pct("LAA_method", True),
                pct("CFNAMM_method")]
    scores = []
    for i in range(len(rows)):
        lm = sum(p[i] for p in lm_parts) / len(lm_parts)
        fe = sum(p[i] for p in fe_parts) / len(fe_parts)
        scores.append(max(lm, fe) + 0.5 * min(lm, fe))
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores = score_rows(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            try:
                k = int(a)
            except ValueError:
                continue
            if 0 <= k < len(rows):
                sel.append(k)
        if sel:
            cand = sel
    cand.sort(key=lambda i: (-scores[i], i))
    picks = cand[:12]
    print("Recommended methods to deep-review (row numbers, most suspect first),")
    print("ranked by size/complexity/nesting (long method) and foreign-data")
    print("access/low locality (feature envy) heuristics; no goal labels were read:")
    for r in picks:
        print(f"  row {r}: score {scores[r]:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
