import csv
import sys
import json


def is_num(name):
    return name[:1].isupper()


def to_f(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def analyse(path, ia, ib):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and not h.endswith("-")]
    ra, rb = rows[ia], rows[ib]

    def score(row):
        vals = [to_f(row[i]) for i in goals]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else 0.0

    sa, sb = score(ra), score(rb)
    better = "a" if sa >= sb else "b"

    ranges = {}
    for i in feats:
        if is_num(header[i]):
            vs = [to_f(r[i]) for r in rows if i < len(r)]
            vs = [v for v in vs if v is not None]
            ranges[i] = (max(vs) - min(vs)) if vs else 0.0

    diffs = []
    for i in feats:
        va, vb = ra[i], rb[i]
        if va == vb or va == "?" or vb == "?":
            continue
        if is_num(header[i]):
            fa, fb = to_f(va), to_f(vb)
            if fa is None or fb is None:
                continue
            rng = ranges.get(i) or 1.0
            d = abs(fa - fb) / rng
        else:
            d = 1.0
        diffs.append((d, i))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:5]

    print(f"Row a (#{ia}) goal score: {sa:.2f}; row b (#{ib}) goal score: {sb:.2f}")
    for i in goals:
        print(f"  {header[i]}: a={ra[i]} b={rb[i]}")
    print(f"Row {better} is the more smelly method (higher is better for the client).")
    print("Features that differ most (range-normalised), most actionable first:")
    for d, i in top:
        print(f"  {header[i]}: a={ra[i]} b={rb[i]} (relative diff {d:.2f})")
    print("Author advice: reduce the largest differences above in the flagged "
          "method (e.g. shrink size/complexity, reduce foreign-data access and coupling).")

    reasons = [{"column": header[i], "a": ra[i], "b": rb[i]} for _, i in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
