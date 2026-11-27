import sys
import json

from ask1 import load, build, rank, to_float
from ask5 import factors


def explain(path, a, b):
    import numpy as np
    header, rows = load(path)
    X, goals, feats = build(header, rows)
    _, _, _, score, cand = rank(path, [a, b])
    better = "a" if score[a] >= score[b] else "b"

    def raw(i, c):
        return rows[i][c] if c < len(rows[i]) else "?"

    def differs(c):
        return raw(a, c) != raw(b, c)

    chosen = []
    _, fac = factors(path, top=15)
    for f in fac:
        c = header.index(f["column"])
        if c not in chosen and differs(c):
            chosen.append(c)
    if len(chosen) < 3:
        sd = np.nanstd(X[:, feats], axis=0)
        sd = np.where(np.isnan(sd) | (sd == 0), 1, sd)
        diffs = []
        for k, c in enumerate(feats):
            if c in chosen:
                continue
            d = abs(X[a, c] - X[b, c]) / sd[k]
            if d == d and d > 0:
                diffs.append((-d, c))
        diffs.sort()
        for _, c in diffs:
            if len(chosen) >= 5:
                break
            chosen.append(c)
    chosen = chosen[:5]

    reasons = [{"column": header[c], "a": raw(a, c), "b": raw(b, c)} for c in chosen]
    return header, better, score, reasons


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, better, score, reasons = explain(path, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    print(f"Row {win} is more likely smelly than row {lose} "
          f"(score {score[win]:.3f} vs {score[lose]:.3f}).")
    print("What the author can act on (metrics where the two methods differ):")
    for r in reasons:
        print(f"  {r['column']}: row {a} = {r['a']}, row {b} = {r['b']}")
    print("Reducing size, complexity, nesting and coupling to other classes' data in these metrics "
          "should lower the smell likelihood.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
