import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def analyse(header, rows):
    goal_i = None
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal_i = i
    gname = header[goal_i]
    data = []
    for idx, r in enumerate(rows):
        try:
            v = float(r[goal_i])
        except (ValueError, IndexError):
            continue
        data.append((idx, r, v))
    n = len(data)
    costs = [d[2] for d in data]
    mean = sum(costs) / n
    sd = math.sqrt(sum((c - mean) ** 2 for c in costs) / max(1, n - 1)) or 1.0
    srt = sorted(costs)
    thr = srt[int(0.75 * (n - 1))]
    base_exp = sum(1 for c in costs if c >= thr) / n

    cands = []
    for i, h in enumerate(header):
        if i == goal_i or h.endswith("X"):
            continue
        groups = {}
        for idx, r, v in data:
            if i >= len(r) or r[i].strip() == "?":
                continue
            groups.setdefault(r[i], []).append(v)
        best = None
        for val, vs in groups.items():
            k = len(vs)
            if k < max(3, int(0.02 * n)) or len(groups) < 2:
                continue
            m = sum(vs) / k
            score = (m - mean) / sd * math.sqrt(k)
            frac = sum(1 for c in vs if c >= thr) / k
            if score > 0 and (best is None or score > best[0]):
                best = (score, h, val, k, m, frac)
        if best:
            cands.append(best)
    cands.sort(reverse=True)
    return gname, n, mean, thr, base_exp, cands


def main():
    header, rows = load(sys.argv[1])
    gname, n, mean, thr, base_exp, cands = analyse(header, rows)
    print(f"{n} runs; mean {gname} = {mean:.4g}; 'expensive' = top quartile (>= {thr:.4g})")
    print(f"Baseline share of expensive runs: {base_exp:.0%}")
    print("Knob settings most associated with expensive runs:")
    factors = []
    for score, h, val, k, m, frac in cands[:6]:
        print(f"  {h} = {val}: {k} runs, mean cost {m:.4g}, {frac:.0%} are expensive")
        factors.append({"column": h, "value": val})
    if len(sys.argv) > 2:
        goal_i = header.index(gname)
        for a in sys.argv[2:]:
            try:
                k = int(a)
                r = rows[k]
            except (ValueError, IndexError):
                continue
            print(f"Row {k}: cost {r[goal_i]}; " + ", ".join(f"{h}={x}" for h, x in zip(header, r) if h != gname))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
