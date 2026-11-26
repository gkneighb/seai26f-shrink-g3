import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v != v:
        return None
    return v


def analyse(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index("Aws-theano-")
    vals = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        v = to_num(r[gi])
        if v is not None:
            vals.append((v, i))
    vals.sort()
    nums = [v for v, _ in vals]
    best = [i for _, i in vals[:5]]
    if nums:
        med = statistics.median(nums)
        if len(nums) >= 4:
            q = statistics.quantiles(nums, n=4)
            q1, q3 = q[0], q[2]
        else:
            q1 = q3 = med
        iqr = q3 - q1
        thr = q1 - 1.5 * iqr
        print("Rows considered: %d; median bill %.4g; Q1 %.4g; Q3 %.4g"
              % (len(nums), med, q1, q3))
        unusual = [i for v, i in vals if v < thr]
        print("Statistical outliers on the cheap side (below %.4g): %d rows" % (thr, len(unusual)))
        print("Cheapest 5 configs (lowest training bill):")
        for v, i in vals[:5]:
            cfg = ", ".join("%s=%s" % (h, rows[i][k]) for k, h in enumerate(header)
                            if k != gi and k < len(rows[i]))
            print("  row %d: bill %.6g | %s" % (i, v, cfg))
    else:
        print("No usable rows.")
    print("RESULT " + json.dumps({"best": best}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    analyse(sys.argv[1], subset)


if __name__ == "__main__":
    main()
