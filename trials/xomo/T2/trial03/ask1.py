import csv
import json
import sys
import math


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [r for r in reader if any(c.strip() for c in r)]
    return header, rows


def goal_columns(header):
    cols = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            cols.append((i, h, -1 if h.endswith("-") else 1))
    return cols


def score_rows(header, rows):
    goals = goal_columns(header)
    vals = {}
    for n, r in enumerate(rows):
        v = []
        ok = True
        for i, _, _ in goals:
            try:
                x = r[i].strip()
                if x == "?" or x == "":
                    ok = False
                    break
                v.append(float(x))
            except (ValueError, IndexError):
                ok = False
                break
        if ok:
            vals[n] = v
    if not vals:
        return []
    k = len(goals)
    lo = [min(v[j] for v in vals.values()) for j in range(k)]
    hi = [max(v[j] for v in vals.values()) for j in range(k)]
    scored = []
    for n, v in vals.items():
        d = 0.0
        for j in range(k):
            span = hi[j] - lo[j]
            z = (v[j] - lo[j]) / span if span else 0.0
            if goals[j][2] > 0:
                z = 1 - z
            d += z * z
        scored.append((math.sqrt(d / k), n))
    scored.sort()
    return scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goals = goal_columns(header)
    scored = score_rows(header, rows)
    best = [n for _, n in scored[:5]]
    print("Plans ranked by closeness to the ideal (0 = best on all of "
          + ", ".join(g[1] for g in goals) + "), goals min-max normalised:")
    for s, n in scored[:5]:
        detail = ", ".join(f"{h}={rows[n][i]}" for i, h, _ in goals)
        print(f"row {n}: distance {s:.4f}  ({detail})")
    if len(sys.argv) > 2:
        rank = {n: (k, s) for k, (s, n) in enumerate(scored)}
        for a in sys.argv[2:]:
            try:
                n = int(a)
            except ValueError:
                continue
            if n in rank:
                print(f"row {n}: rank {rank[n][0]}, distance {rank[n][1]:.4f}")
            else:
                print(f"row {n}: not scored")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
