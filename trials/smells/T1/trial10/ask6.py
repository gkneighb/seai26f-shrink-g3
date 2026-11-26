import csv
import json
import math
import sys


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def main():
    path = sys.argv[1]
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore]

    def score(row):
        s = 0.0
        for i in goals:
            v = to_num(row[i])
            if v is None:
                continue
            s += v if header[i].endswith("+") else -v
        return s

    ra, rb = rows[a], rows[b]
    sa, sb = score(ra), score(rb)
    better = "a" if sa >= sb else "b"

    # column spread for normalising differences
    spread = {}
    for i in feats:
        vals = [to_num(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        if len(vals) > 1:
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
            spread[i] = sd if sd > 0 else 1.0
        else:
            spread[i] = 1.0

    diffs = []
    for i in feats:
        va, vb = ra[i], rb[i]
        if va == vb or va == "?" or vb == "?":
            continue
        na, nb = to_num(va), to_num(vb)
        if na is None or nb is None:
            d = 1.0
        else:
            d = abs(na - nb) / spread[i]
        if d > 0:
            diffs.append((d, i))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:5]

    print(f"Row {a}: " + ", ".join(f"{header[i]}={ra[i]}" for i in goals))
    print(f"Row {b}: " + ", ".join(f"{header[i]}={rb[i]}" for i in goals))
    print(f"Row {better} is the more smelly method (higher goal score), so it is the one to flag.")
    print("Main differences the author can act on:")
    for d, i in top:
        print(f"  {header[i]}: row {a} = {ra[i]}, row {b} = {rb[i]}")

    reasons = [{"column": header[i], "a": ra[i], "b": rb[i]} for d, i in top]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
