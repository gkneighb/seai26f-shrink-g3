import json
import sys

import numpy as np

from ask2 import build


def heuristic(path):
    header, goal_idx, X, G = build(path)
    feat = [h for i, h in enumerate(header)
            if i not in goal_idx and h[:1].isupper() and not h.endswith("X")]
    n = len(X)

    def z(name, sign=1.0):
        if name not in feat:
            return np.zeros(n)
        v = np.log1p(np.maximum(X[:, feat.index(name)], 0))
        sd = v.std()
        return sign * (v - v.mean()) / (sd if sd > 0 else 1.0)

    lm = z("LOC_method") + z("CYCLO_method") + z("MAXNESTING_method") + z("NOLV_method")
    fe = z("ATFD_method") + z("FDP_method") + z("CINT_method") + z("CFNAMM_method") \
        + z("LAA_method", -1.0)
    return G, lm / 4 + fe / 5, lm, fe


def analyse(path, k=12, n_label=6):
    G, score, lm, fe = heuristic(path)
    n = len(score)
    k = min(k, n)
    order = list(np.argsort(-score))
    # spread of labelled rows across the top of the ranking
    pool = order[:max(k * 2, n_label)]
    step = max(1, len(pool) // n_label)
    labelled = [int(r) for r in pool[::step][:n_label]]
    smelly = [r for r in labelled if np.nansum(G[r]) > 0]
    clean = set(r for r in labelled if r not in smelly)
    picks = list(smelly)
    for r in order:
        r = int(r)
        if len(picks) >= k:
            break
        if r in picks or r in clean:
            continue
        picks.append(r)
    print(f"Review these {len(picks)} methods (best first); ranked by size/complexity "
          f"and envy metrics, checked against {len(labelled)} labelled rows:")
    print(", ".join(str(p) for p in picks))
    return labelled, picks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    labelled, picks = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
