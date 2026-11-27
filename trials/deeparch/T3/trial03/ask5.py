import sys
import csv
import json
import math
from collections import defaultdict


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def roles(header):
    info = []
    for i, name in enumerate(header):
        ignore = name.endswith("X")
        goal = name.endswith("+") or name.endswith("-")
        numeric = name[:1].isupper()
        info.append(dict(i=i, name=name, ignore=ignore, goal=goal,
                         numeric=numeric, minimise=name.endswith("-")))
    return info


def analyse(header, rows):
    info = roles(header)
    goal = [c for c in info if c["goal"]][0]
    gi = goal["i"]
    data = []
    for idx, row in enumerate(rows):
        try:
            y = float(row[gi])
        except (ValueError, IndexError):
            continue
        data.append((idx, row, y))
    ys = [d[2] for d in data]
    n = len(ys)
    mean = sum(ys) / n
    var = sum((y - mean) ** 2 for y in ys) / max(n - 1, 1)
    sd = math.sqrt(var) or 1.0
    sign = 1.0 if goal["minimise"] else -1.0  # "bad" = high cost when minimising
    srt = sorted(ys)
    thr = srt[int(0.75 * (n - 1))]

    feats = [c for c in info if not c["goal"] and not c["ignore"]]
    col_scores = []
    cands = []
    minsup = max(5, int(0.03 * n))
    for c in feats:
        groups = defaultdict(list)
        for idx, row, y in data:
            v = row[c["i"]].strip()
            if v == "?":
                continue
            groups[v].append(y)
        ss_b = sum(len(g) * (sum(g) / len(g) - mean) ** 2 for g in groups.values())
        ss_t = sum((y - mean) ** 2 for y in ys) or 1.0
        col_scores.append((ss_b / ss_t, c["name"]))
        for v, g in groups.items():
            m = len(g)
            if m < minsup or m > n - minsup:
                continue
            gm = sum(g) / m
            rest = n - m
            rm = (sum(ys) - sum(g)) / rest
            t = sign * (gm - rm) / (sd * math.sqrt(1.0 / m + 1.0 / rest))
            share = sum(1 for y in g if (y >= thr) == (sign > 0)) / m
            cands.append((t, c["name"], v, m, gm, share))
    col_scores.sort(reverse=True)
    cands.sort(reverse=True)
    return data, goal, mean, thr, col_scores, cands


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [row numbers]")
        return
    header, rows = load(sys.argv[1])
    data, goal, mean, thr, col_scores, cands = analyse(header, rows)
    print("Rows with a valid bill: %d, mean %s = %.4g, expensive = top quarter (>= %.4g)"
          % (len(data), goal["name"], mean, thr))
    print("\nHow much of the bill's variation each knob explains:")
    for s, name in col_scores:
        print("  %-22s %5.1f%%" % (name, 100 * s))

    chosen = []
    used = set()
    for t, name, v, m, gm, share in cands:
        if t <= 2.0 or name in used:
            continue
        used.add(name)
        chosen.append((name, v, m, gm, share, t))
        if len(chosen) == 6:
            break
    print("\nSettings that go with expensive runs:")
    for name, v, m, gm, share, t in chosen:
        print("  %s = %s: %d runs, mean bill %.4g (overall %.4g), %.0f%% of them in the expensive quarter"
              % (name, v, m, gm, mean, 100 * share))
    if not chosen:
        print("  no single setting stands out clearly")

    if len(sys.argv) > 2:
        print("\nRequested rows:")
        for a in sys.argv[2:]:
            try:
                k = int(a)
                row = rows[k]
            except (ValueError, IndexError):
                print("  row %s: not found" % a)
                continue
            hit = [h for h in header if False]
            flags = []
            for name, v, *_ in chosen:
                if row[header.index(name)].strip() == v:
                    flags.append("%s=%s" % (name, v))
            print("  row %d: %s=%s; matches: %s" % (
                k, goal["name"], row[header.index(goal["name"])],
                ", ".join(flags) or "none"))

    factors = [{"column": name, "value": v} for name, v, *_ in chosen]
    for f in factors:
        # keep numeric-looking values as numbers
        try:
            f["value"] = float(f["value"]) if "." in str(f["value"]) or "e" in str(f["value"]).lower() else int(f["value"])
        except ValueError:
            pass
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
