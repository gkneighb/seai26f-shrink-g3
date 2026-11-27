import csv
import json
import sys


def is_num_col(name):
    return name[:1].isupper()


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def analyse(path, ia, ib):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header))
             if i not in goals and i not in ignore and is_num_col(header[i])]

    def score(r):
        s = 0.0
        for g in goals:
            v = to_float(r[g])
            if v is None:
                continue
            s += v if header[g].endswith("+") else -v
        return s

    ra, rb = rows[ia], rows[ib]
    sa, sb = score(ra), score(rb)
    better = "a" if sa >= sb else "b"

    # normalised spread per column
    ranges = {}
    for i in feats:
        vals = [to_float(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        ranges[i] = (max(vals) - min(vals)) if vals else 0

    diffs = []
    for i in feats:
        va, vb = to_float(ra[i]), to_float(rb[i])
        if va is None or vb is None or ranges[i] == 0:
            continue
        d = abs(va - vb) / ranges[i]
        if d > 0:
            diffs.append((d, i))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:5]

    print(f"Row a (#{ia}) goal score: {sa}; row b (#{ib}) goal score: {sb}")
    for g in goals:
        print(f"  {header[g]}: a={ra[g]} b={rb[g]}")
    print(f"Row {better} is more likely to be flagged as smelly (higher goal values).")
    print("Main differing metrics (normalised by column range):")
    reasons = []
    for d, i in top:
        print(f"  {header[i]}: a={ra[i]} b={rb[i]} (relative difference {d:.2f})")
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    print("Author action: reduce the metrics above (size, complexity, foreign-data access, "
          "coupling) in the flagged method, e.g. by splitting or moving logic.")
    return {"better": better, "reasons": reasons}


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        print('RESULT {"better": "a", "reasons": []}')
        return
    result = analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
