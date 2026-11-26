import sys
import json

import numpy as np

from ask1 import load, score_rows
from ask5 import factors


def raw(row, i):
    return row[i] if i < len(row) else ""


def explain(header, rows, a, b):
    idx = {h: i for i, h in enumerate(header)}
    scores, y, feats = score_rows(header, rows)
    if y[a] != y[b]:
        better = "a" if y[a] > y[b] else "b"
    else:
        better = "a" if scores[a] >= scores[b] else "b"

    _, res = factors(header, rows, top=12)
    cols = [f for _, f, _, _ in res]
    chosen = []
    for f in cols:
        va, vb = raw(rows[a], idx[f]).strip(), raw(rows[b], idx[f]).strip()
        if va != vb:
            chosen.append(f)
        if len(chosen) >= 5:
            break

    if not chosen:
        # fallback: largest standardized differences
        diffs = []
        for f in feats:
            col = []
            for r in rows:
                try:
                    col.append(float(raw(r, idx[f])))
                except ValueError:
                    col.append(np.nan)
            col = np.array(col)
            sd = np.nanstd(col)
            if sd > 0 and not np.isnan(col[a]) and not np.isnan(col[b]):
                diffs.append((abs(col[a] - col[b]) / sd, f))
        diffs.sort(reverse=True)
        chosen = [f for d, f in diffs[:5] if d > 0]

    reasons = [{"column": f, "a": raw(rows[a], idx[f]), "b": raw(rows[b], idx[f])}
               for f in chosen]
    return better, reasons, y, scores


def main():
    path = sys.argv[1]
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    header, rows = load(path)
    better, reasons, y, scores = explain(header, rows, a, b)
    w, l = (a, b) if better == "a" else (b, a)
    print("Row %d is the smellier method (smells LM+/FE+ = %d, model score %.3f) "
          "versus row %d (smells = %d, score %.3f)."
          % (w, int(y[w]), scores[w], l, int(y[l]), scores[l]))
    print("Metrics the author can act on (values for row %d vs row %d):" % (a, b))
    for r in reasons:
        print("  %s: %s vs %s" % (r["column"], r["a"], r["b"]))
    print("Reducing these (shorter, less complex, fewer foreign-data accesses) "
          "lowers the chance of being flagged.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
