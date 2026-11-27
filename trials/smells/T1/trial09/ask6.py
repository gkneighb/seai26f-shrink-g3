import csv
import sys
import statistics


def is_num_col(name):
    return name[:1].isupper()


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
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
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and is_num_col(h)]

    def score(r):
        s = 0.0
        for g in goals:
            v = to_float(r[g]) if g < len(r) else None
            if v is None:
                continue
            s += v if header[g].endswith("+") else -v
        return s

    ra, rb = rows[ia], rows[ib]
    sa, sb = score(ra), score(rb)
    better = "a" if sa >= sb else "b"

    sd = {}
    for i in feats:
        vals = [to_float(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        sd[i] = s if s > 0 else 1.0

    diffs = []
    for i in feats:
        va, vb = to_float(ra[i]), to_float(rb[i])
        if va is None or vb is None or va == vb:
            continue
        diffs.append((abs(va - vb) / sd[i], i))
    diffs.sort(reverse=True)
    top = diffs[:5]

    print(f"Row a = {ia}, row b = {ib}")
    for g in goals:
        print(f"  {header[g]}: a={ra[g]} b={rb[g]}")
    print(f"Row {better} is the stronger smell candidate (goal score a={sa:g}, b={sb:g}).")
    print("Main differences the author can act on (largest standardized gaps):")
    reasons = []
    for d, i in top:
        print(f"  {header[i]}: a={ra[i]} b={rb[i]}  (gap {d:.2f} std devs)")
        reasons.append({"column": header[i], "a": ra[i], "b": rb[i]})
    return better, reasons


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row_a row_b]")
        return
    ia = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ib = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    better, reasons = analyse(sys.argv[1], ia, ib)
    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
