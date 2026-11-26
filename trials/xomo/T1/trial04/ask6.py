import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def is_num(name):
    return name[0].isupper()


def goal_cols(header):
    return [i for i, h in enumerate(header) if h[-1] in "+-"]


def num(v):
    if v == "?":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def ranges(data, cols):
    out = {}
    for i in cols:
        vals = [num(r[i]) for r in data if i < len(r)]
        vals = [v for v in vals if v is not None]
        out[i] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    return out


def norm(v, rng):
    lo, hi = rng
    return (v - lo) / (hi - lo) if hi > lo else 0.0


def compare(header, data, ra, rb):
    cols = goal_cols(header)
    rg = ranges(data, cols)
    xs, ys, used = [], [], []
    for i in cols:
        x, y = num(ra[i]), num(rb[i])
        if x is None or y is None:
            continue
        xs.append(norm(x, rg[i]))
        ys.append(norm(y, rg[i]))
        used.append(i)
    n = max(len(used), 1)

    def weight(i):
        return 1 if header[i][-1] == "+" else -1

    def loss(p, q):
        return sum(-math.exp(weight(i) * (a - b) / n)
                   for i, a, b in zip(used, p, q)) / n

    better = "a" if loss(xs, ys) <= loss(ys, xs) else "b"
    return better, used


def main():
    path = sys.argv[1]
    header, data = load(path)
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    ra, rb = data[ia], data[ib]
    better, used = compare(header, data, ra, rb)
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    wname, lname = ("A", "B") if better == "a" else ("B", "A")

    reasons = []
    pro, con = [], []
    for i in used:
        w, l = num(win[i]), num(lose[i])
        if w == l:
            continue
        maximise = header[i][-1] == "+"
        good = (w > l) if maximise else (w < l)
        (pro if good else con).append(i)
    for i in pro:
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})

    print(f"Plan {wname} (row {ia if better == 'a' else ib}) is preferred over plan {lname} "
          f"(row {ib if better == 'a' else ia}).")
    print("Basis: all four goals (effort, months, defects, risks) are lower-is-better; "
          "each was scaled to the range seen across all plans in the data, "
          "and the plans were compared on the combined result.")
    for i in pro:
        print(f"- {header[i]}: plan {wname} has {win[i]} versus {lose[i]} for plan {lname} (better).")
    for i in con:
        print(f"- Caveat, {header[i]}: plan {wname} has {win[i]} versus {lose[i]} "
              f"for plan {lname} (worse).")
    if not pro:
        print("- No goal is clearly better for the preferred plan; the choice rests on the combined result.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
