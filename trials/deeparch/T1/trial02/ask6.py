import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def slope(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var


def analyse(path, ia, ib):
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    ra, rb = rows[ia], rows[ib]
    ga, gb = num(ra[gi]), num(rb[gi])
    if ga is None or gb is None:
        print("Cannot compare: a bill is missing for one of the rows.")
        print("RESULT " + json.dumps({"better": "a", "reasons": []}))
        return
    better = "a" if ga <= gb else "b"
    rbest, rworst = (ra, rb) if better == "a" else (rb, ra)
    gbest, gworst = min(ga, gb), max(ga, gb)

    print(f"Row a bill: {ra[gi]}   Row b bill: {rb[gi]}")
    print(f"Launch row {better}: its bill is lower by {gworst - gbest:.6g} "
          f"({(gworst - gbest) / abs(gworst) * 100:.1f}% less)." if gworst else
          f"Launch row {better}.")

    cands = []
    for j, name in enumerate(header):
        if j == gi or name.endswith("X"):
            continue
        va, vb = ra[j], rb[j]
        if va == vb:
            continue
        xs, ys = [], []
        for row in rows:
            x, y = num(row[j]), num(row[gi])
            if x is not None and y is not None:
                xs.append(x)
                ys.append(y)
        xb, xw = num(rbest[j]), num(rworst[j])
        if xb is None or xw is None:
            continue
        s = slope(xs, ys)
        delta = s * (xb - xw)  # predicted bill change of best vs worst row
        cands.append((delta, name))

    cands.sort()
    favour = [c for c in cands if c[0] < 0][:3]
    if not favour:
        favour = sorted(cands, key=lambda c: -abs(c[0]))[:3]

    print("Settings that differ and, across all recorded runs, tend to lower the bill "
          "in the chosen row's direction:")
    reasons = [{"column": goal, "a": ra[gi], "b": rb[gi]}]
    for delta, name in favour:
        j = header.index(name)
        print(f"  {name}: a={ra[j]}, b={rb[j]} (trend-predicted bill effect {delta:+.4g})")
        reasons.append({"column": name, "a": ra[j], "b": rb[j]})
    print("Note: effects are linear trends over the dataset, not proof of causation.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
