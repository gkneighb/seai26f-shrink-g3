import csv
import json
import sys


def parse_header(header):
    cols = []
    for i, name in enumerate(header):
        ignore = name.endswith("X")
        base = name[:-1] if name and name[-1] in "+-X" else name
        goal = None
        if name.endswith("+"):
            goal = "max"
        elif name.endswith("-"):
            goal = "min"
        is_number = bool(name) and name[0].isupper()
        cols.append({"i": i, "name": name, "ignore": ignore, "goal": goal,
                     "number": is_number, "base": base})
    return cols


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def main():
    path = sys.argv[1]
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    cols = parse_header(header)
    ra = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rb = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    A, B = rows[ra], rows[rb]

    goal = next((c for c in cols if c["goal"] and not c["ignore"]), None)
    gi = goal["i"]
    ga, gb = to_float(A[gi]), to_float(B[gi])
    minimise = goal["goal"] == "min"

    if ga is None and gb is None:
        better = "a"
    elif ga is None:
        better = "b"
    elif gb is None:
        better = "a"
    elif ga == gb:
        better = "a"
    elif minimise:
        better = "a" if ga < gb else "b"
    else:
        better = "a" if ga > gb else "b"

    good, bad = (A, B) if better == "a" else (B, A)

    goal_vals = [(r, to_float(r[gi])) for r in rows]
    goal_vals = [(r, v) for r, v in goal_vals if v is not None]

    cands = []
    for c in cols:
        if c["ignore"] or c["goal"] or c["i"] == gi:
            continue
        i = c["i"]
        va, vb = A[i], B[i]
        if va == vb or va == "?" or vb == "?":
            continue
        gv, bv = good[i], bad[i]
        mg = mean([v for r, v in goal_vals if r[i] == gv])
        mb = mean([v for r, v in goal_vals if r[i] == bv])
        if mg is None or mb is None:
            continue
        gap = (mb - mg) if minimise else (mg - mb)
        cands.append((gap, c["name"], va, vb, mg, mb))
    cands.sort(key=lambda t: -t[0])
    supportive = [t for t in cands if t[0] > 0][:3]

    print("Comparison of row %d (a) and row %d (b) on %s (%s is better)."
          % (ra, rb, goal["name"], "lower" if minimise else "higher"))
    print("Row a bill: %s" % A[gi])
    print("Row b bill: %s" % B[gi])
    if ga is not None and gb is not None and ga != gb:
        diff = abs(ga - gb)
        worse = max(ga, gb) if minimise else min(ga, gb)
        pct = 100.0 * diff / abs(worse) if worse else 0.0
        print("Launch row %s: it is cheaper by %.4g (%.1f%% less than the other)."
              % (better, diff, pct))
    else:
        print("Launch row %s (bills are equal or unknown)." % better)
    if supportive:
        print("Settings that differ, and what the historical data says about them "
              "(mean bill across all runs sharing that setting):")
        for gap, name, va, vb, mg, mb in supportive:
            print("  %s: a=%s, b=%s; mean bill for the chosen row's value %.4g vs %.4g for the other"
                  % (name, va, vb, mg, mb))
    else:
        print("No single differing setting stands out in the historical data.")

    reasons = [{"column": goal["name"], "a": A[gi], "b": B[gi]}]
    for gap, name, va, vb, mg, mb in supportive:
        reasons.append({"column": name, "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
