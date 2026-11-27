import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def is_number_col(name):
    return name[:1].isupper()


def main():
    path = sys.argv[1]
    sel = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    header, data = load(path)
    goal_idx = None
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal_idx = i
            break
    gname = header[goal_idx]
    sign = -1 if gname.endswith("-") else 1  # we want 'bad' = expensive = high cost

    goals = []
    for r in data:
        try:
            goals.append(float(r[goal_idx]))
        except (ValueError, IndexError):
            goals.append(None)
    valid = [g for g in goals if g is not None]
    n = len(valid)
    sv = sorted(valid)
    thr = sv[int(0.75 * (n - 1))]
    exp = [g is not None and g > thr for g in goals]
    base = sum(exp) / max(1, sum(g is not None for g in goals))
    mean_all = sum(valid) / n
    print(f"{n} runs; {gname} mean {mean_all:.4g}, median {sv[n // 2]:.4g}, "
          f"max {sv[-1]:.4g}. 'Expensive' = above {thr:.4g} (top quarter).")

    cands = []
    for ci, name in enumerate(header):
        if ci == goal_idx or name.endswith("X"):
            continue
        groups = {}
        for ri, r in enumerate(data):
            if goals[ri] is None or ci >= len(r):
                continue
            v = r[ci].strip()
            if v == "?" or v == "":
                continue
            groups.setdefault(v, []).append(ri)
        best = None
        for v, idxs in groups.items():
            c = len(idxs)
            if c < max(3, 0.02 * n):
                continue
            p = sum(exp[i] for i in idxs) / c
            m = sum(goals[i] for i in idxs) / c
            score = (p - base) * math.sqrt(c)
            if best is None or score > best[0]:
                best = (score, name, v, c, p, m)
        if best and best[4] > base:
            cands.append(best)
    cands.sort(reverse=True)
    top = cands[:6]
    print("\nValues most associated with expensive runs (one per knob):")
    for s, name, v, c, p, m in top:
        print(f"  {name} = {v}: {c} runs, {p*100:.0f}% expensive "
              f"(vs {base*100:.0f}% overall), mean {gname} {m:.4g}")

    if sel:
        print("\nRequested rows:")
        for i in sel:
            if 0 <= i < len(data):
                print(f"  row {i}: {gname}={data[i][goal_idx]}, "
                      f"{'expensive' if exp[i] else 'not expensive'}")

    factors = [{"column": name, "value": v} for s, name, v, c, p, m in top]
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
