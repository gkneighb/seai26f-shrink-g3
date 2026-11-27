import sys
import json

from ask1 import load, build


def pct(v):
    import numpy as np
    n = len(v)
    out = np.full(n, 0.5)
    ok = ~np.isnan(v)
    if ok.sum() == 0:
        return out
    vv = v[ok]
    order = vv.argsort(kind="stable")
    ranks = np.empty(len(vv))
    ranks[order] = np.arange(len(vv))
    # average ties
    srt = vv[order]
    i = 0
    while i < len(srt):
        j = i
        while j + 1 < len(srt) and srt[j + 1] == srt[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    out[ok] = ranks / max(len(vv) - 1, 1)
    return out


def heuristic(path):
    import numpy as np
    header, rows = load(path)
    X, goals, feats = build(header, rows)  # goal columns are never used below
    n = len(rows)

    def col(name, invert=False):
        if name not in header:
            return None
        p = pct(X[:, header.index(name)])
        return 1 - p if invert else p

    def avg(parts):
        parts = [p for p in parts if p is not None]
        return np.mean(parts, axis=0) if parts else np.zeros(n)

    lm = avg([col("LOC_method"), col("CYCLO_method"), col("MAXNESTING_method"),
              col("NOLV_method"), col("CC_method")])
    fe = avg([col("ATFD_method"), col("FDP_method"), col("LAA_method", True),
              col("CFNAMM_method"), col("CINT_method")])
    score = np.maximum(lm, fe) + 0.3 * (lm + fe)
    return header, score


def main():
    path = sys.argv[1]
    header, score = heuristic(path)
    order = sorted(range(len(score)), key=lambda i: (-score[i], i))
    picks = order[:12]
    print("Twelve methods to deep-review first (rows numbered from 0), "
          "ranked by size, complexity, nesting and foreign-data-access metrics "
          "(no goal labels were inspected):")
    for i in picks:
        print(f"  row {i}: score={score[i]:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
