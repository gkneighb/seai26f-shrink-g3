import sys
import csv
import json
from collections import defaultdict


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    info = []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        is_num = name[:1].isupper()
        goal = name.endswith("+") or name.endswith("-")
        info.append((i, name, is_num, goal))
    return info


def analyse(path, picked):
    header, rows = load(path)
    info = roles(header)
    goals = [c for c in info if c[3]]
    if not goals:
        print("no goal column")
        return []
    gi, gname = goals[0][0], goals[0][1]
    minimise = gname.endswith("-")

    data = []
    for idx, r in enumerate(rows):
        try:
            y = float(r[gi])
        except (ValueError, IndexError):
            continue
        data.append((idx, y, r))
    if not data:
        return []

    # "bad" = expensive (for minimise: high values)
    if picked:
        ps = set(picked)
        bad = {idx for idx, _, _ in data if idx in ps}
    else:
        ys = sorted(y for _, y, _ in data)
        k = int(0.75 * (len(ys) - 1))
        thr = ys[k]
        if minimise:
            bad = {idx for idx, y, _ in data if y > thr}
        else:
            bad = {idx for idx, y, _ in data if y < thr}
    n = len(data)
    base = len(bad) / n
    mean_all = sum(y for _, y, _ in data) / n
    print(f"{n} runs; analysing {len(bad)} expensive runs "
          f"({'selected rows' if picked else 'top quartile of ' + gname}); "
          f"mean {gname} = {mean_all:.3f}")

    cands = []
    col_eta = {}
    for ci, name, is_num, goal in info:
        if goal:
            continue
        groups = defaultdict(list)
        for idx, y, r in data:
            if ci < len(r) and r[ci].strip() != "?":
                groups[r[ci].strip()].append((idx, y))
        if len(groups) < 2:
            continue
        # variance explained
        ss_t = sum((y - mean_all) ** 2 for g in groups.values() for _, y in g)
        ss_b = 0.0
        for g in groups.values():
            m = sum(y for _, y in g) / len(g)
            ss_b += len(g) * (m - mean_all) ** 2
        col_eta[name] = ss_b / ss_t if ss_t > 0 else 0.0
        for v, g in groups.items():
            m = len(g)
            if m < 3:
                continue
            nb = sum(1 for idx, _ in g if idx in bad)
            p = nb / m
            lift = p - base
            if lift <= 0:
                continue
            score = lift * (m ** 0.5)
            mean_v = sum(y for _, y in g) / m
            cands.append((score, name, v, p, m, mean_v))

    print("\nKnob importance (share of bill variance explained):")
    for name, e in sorted(col_eta.items(), key=lambda t: -t[1]):
        print(f"  {name}: {e:.3f}")

    cands.sort(reverse=True)
    print("\nValues most associated with expensive runs:")
    out = []
    for score, name, v, p, m, mv in cands[:6]:
        print(f"  {name} = {v}: {p:.0%} of {m} runs expensive "
              f"(baseline {base:.0%}), mean {gname} {mv:.3f}")
        out.append({"column": name, "value": v})
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    picked = []
    for a in sys.argv[2:]:
        try:
            picked.append(int(a))
        except ValueError:
            pass
    factors = analyse(sys.argv[1], picked)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
