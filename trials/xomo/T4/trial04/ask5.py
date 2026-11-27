import sys
import json

import numpy as np

from ask1 import load, to_num, score_rows, goal_columns


def best_for_column(vals, bad, good):
    """vals: list of numbers or None. Returns (score, lo, hi) of best range."""
    known = sorted({v for v in vals if v is not None})
    if len(known) < 2:
        return None
    if len(known) > 12:
        arr = np.array([v for v in vals if v is not None])
        edges = sorted(set(float(np.quantile(arr, q)) for q in np.linspace(0, 1, 11)))
    else:
        edges = known
    nb, ng = max(len(bad), 1), max(len(good), 1)
    best = None
    for a in range(len(edges)):
        for b in range(a, len(edges)):
            lo, hi = edges[a], edges[b]
            if a == 0 and b == len(edges) - 1:
                continue
            ib = sum(1 for r in bad if vals[r] is not None and lo <= vals[r] <= hi)
            ig = sum(1 for r in good if vals[r] is not None and lo <= vals[r] <= hi)
            s = ib / nb - ig / ng
            if best is None or s > best[0] + 1e-12:
                best = (s, lo, hi)
    return best


def analyse(header, data):
    gi = [i for i, _ in goal_columns(header)]
    rows = [r for r in range(len(data))
            if any(i < len(data[r]) and to_num(data[r][i]) is not None for i in gi)]
    if len(rows) < 4:
        return [], 0
    scores, _, _ = score_rows(header, data, rows)
    order = sorted(rows, key=lambda r: (-scores[r], r))
    k = max(1, len(rows) // 4)
    bad = order[:k]
    good = order[k:]
    cands = []
    gset = set(gi)
    for i, h in enumerate(header):
        if i in gset or h.endswith("X"):
            continue
        raw = [data[r][i].strip() if i < len(data[r]) else "?" for r in range(len(data))]
        nums = [to_num(v) for v in raw]
        nonmiss = [v for v in raw if v not in ("?", "")]
        numeric = h[:1].isupper() and nonmiss and \
            sum(1 for v in nums if v is not None) >= 0.9 * len(nonmiss)
        if numeric:
            res = best_for_column(nums, bad, good)
            if res and res[0] > 0:
                cands.append((res[0], {"column": h, "lo": res[1], "hi": res[2]}))
        else:
            cats = sorted(set(nonmiss))
            if len(cats) < 2 or len(cats) > 20:
                continue
            nb, ng = len(bad), max(len(good), 1)
            bestc = None
            for c in cats:
                s = sum(1 for r in bad if raw[r] == c) / nb - \
                    sum(1 for r in good if raw[r] == c) / ng
                if bestc is None or s > bestc[0]:
                    bestc = (s, c)
            if bestc and bestc[0] > 0:
                cands.append((bestc[0], {"column": h, "value": bestc[1]}))
    cands.sort(key=lambda t: -t[0])
    return [c for c in cands[:6]], len(bad)


def main():
    header, data = load(sys.argv[1])
    top, nbad = analyse(header, data)
    print(f"Bad plans = worst quarter ({nbad}) by normalised distance to ideal on "
          f"effort, months, defects, risks. Settings most characteristic of them "
          f"(share of bad plans minus share of other plans inside the range):")
    for s, f in top:
        if "value" in f:
            print(f"  {f['column']} = {f['value']}  (separation {s:.2f})")
        else:
            print(f"  {f['column']} in [{f['lo']}, {f['hi']}]  (separation {s:.2f})")
    print("RESULT " + json.dumps({"factors": [f for _, f in top]}))


if __name__ == "__main__":
    main()
