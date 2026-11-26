import csv
import json
import sys
from collections import defaultdict


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goal = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-"):
            goal = i
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    ra, rb = rows[a], rows[b]
    ga, gb = num(ra[goal]), num(rb[goal])
    if ga is None or gb is None:
        better = "a" if gb is None else "b"
        if ga is None and gb is None:
            better = "a"
    else:
        better = "a" if ga <= gb else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    # mean goal per value for each symbolic column
    overall = [num(r[goal]) for r in rows if num(r[goal]) is not None]
    gmean = sum(overall) / len(overall) if overall else 0.0
    cands = []
    for i, h in enumerate(header):
        if i == goal or i in ignore or ra[i] == rb[i] or ra[i] == "?" or rb[i] == "?":
            continue
        stats = defaultdict(list)
        for r in rows:
            g = num(r[goal])
            if g is not None and r[i] != "?":
                stats[r[i]].append(g)
        def m(v):
            l = stats.get(v)
            return sum(l) / len(l) if l else gmean
        gain = m(lose[i]) - m(win[i])  # positive: winner's value is typically cheaper
        cands.append((gain, i))
    cands.sort(reverse=True)
    chosen = [i for g, i in cands if g > 0][:3]

    print(f"Row {a} (a) bill: {ra[goal]}; row {b} (b) bill: {rb[goal]}; lower is better.")
    print(f"Launch row {a if better == 'a' else b} ({better}).")
    print("Supporting differences (typical bill across all runs for each setting):")
    for i in chosen:
        print(f"- {header[i]}: a={ra[i]}, b={rb[i]}")
    reasons = [{"column": header[goal], "a": ra[goal], "b": rb[goal]}]
    for i in chosen:
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
