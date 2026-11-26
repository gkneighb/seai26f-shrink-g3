import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:]]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(path, a, b):
    header, data = load(path)
    goals = [i for i, h in enumerate(header) if h[-1] in "+-" and not h.endswith("X")]
    # normalise each goal over the whole dataset
    stats = {}
    for i in goals:
        vals = [num(r[i]) for r in data if i < len(r) and r[i] != "?" and num(r[i]) is not None]
        stats[i] = (min(vals), max(vals)) if vals else (0, 1)

    def norm(row, i):
        v = num(row[i]) if i < len(row) else None
        if v is None:
            return None
        lo, hi = stats[i]
        n = (v - lo) / (hi - lo) if hi > lo else 0.0
        return 1 - n if header[i].endswith("+") else n  # lower is better

    ra, rb = data[a], data[b]
    la, lb, ca = [], [], 0
    diffs = []
    for i in goals:
        na, nb = norm(ra, i), norm(rb, i)
        if na is None or nb is None:
            continue
        la.append(na)
        lb.append(nb)
        diffs.append((i, na, nb))
    sa = sum(la) / len(la) if la else 0
    sb = sum(lb) / len(lb) if lb else 0
    better = "a" if sa <= sb else "b"

    reasons = []
    lines = []
    for i, na, nb in diffs:
        win_a = na < nb
        win_b = nb < na
        if (better == "a" and win_a) or (better == "b" and win_b):
            reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
            w = "a" if win_a else "b"
            lines.append(
                f"- {header[i]}: plan {w} is better (plan a = {ra[i]}, plan b = {rb[i]})."
            )
    other = [header[i] for i, na, nb in diffs
             if (better == "a" and nb < na) or (better == "b" and na < nb)]

    print(f"Comparing plan A (row {a}) with plan B (row {b}) on the goals "
          f"(all to be minimised unless marked +).")
    print(f"Overall normalised loss (0 best, 1 worst; mean over goals): "
          f"A = {sa:.3f}, B = {sb:.3f}.")
    print(f"Plan {better.upper()} is the better plan. Reasons:")
    for l in lines:
        print(l)
    if other:
        print("Points in favour of the other plan: " + ", ".join(other) + ".")
    else:
        print("The other plan is not better on any goal.")
    if not reasons and diffs:
        # tie fallback: report all goals
        for i, na, nb in diffs:
            reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    path = sys.argv[1]
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    analyse(path, a, b)


if __name__ == "__main__":
    main()
