import csv
import json
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def pct_ranks(vals):
    idx = [i for i, v in enumerate(vals) if v is not None]
    idx.sort(key=lambda i: vals[i])
    n = len(idx)
    out = [0.0] * len(vals)
    pos = 0
    while pos < n:
        end = pos
        while end + 1 < n and vals[idx[end + 1]] == vals[idx[pos]]:
            end += 1
        r = (pos + end) / 2.0 / max(n - 1, 1)
        for k in range(pos, end + 1):
            out[idx[k]] = r
        pos = end + 1
    return out


def main(path, only=None):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = list(range(len(rows)))
    if only:
        ids = [i for i in only if 0 <= i < len(rows)]

    def col(name):
        return [num(rows[i].get(name)) for i in ids]

    def pr(name, invert=False):
        r = pct_ranks(col(name))
        return [1 - x for x in r] if invert else r

    lm_cols = [pr(c) for c in ("LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method")]
    fe_cols = [pr("ATFD_method"), pr("FDP_method"), pr("LAA_method", True), pr("CFNAMM_method")]
    scored = []
    for k, i in enumerate(ids):
        lm = sum(c[k] for c in lm_cols) / len(lm_cols)
        fe = sum(c[k] for c in fe_cols) / len(fe_cols)
        s = 0.5 * (lm + fe) + 0.5 * max(lm, fe)
        scored.append((s, i, lm, fe))
    scored.sort(key=lambda t: -t[0])
    top = scored[:12]
    print("Recommended methods to deep-review (row number, heuristic score, long-method signal, envy signal):")
    for s, i, lm, fe in top:
        print(f"row {i}: score={s:.3f} LM-signal={lm:.3f} FE-signal={fe:.3f}")
    print("Ranking is from code metrics only (size, complexity, nesting, foreign data access, locality); no goal labels were examined.")
    print("RESULT " + json.dumps({"labelled": [], "picks": [t[1] for t in top]}))


if __name__ == "__main__":
    args = sys.argv[1:]
    only = [int(a) for a in args[1:]] if len(args) > 1 else None
    main(args[0], only)
