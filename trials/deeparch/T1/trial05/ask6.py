import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def group_mean(rows, ci, gi, value):
    vals = []
    for r in rows:
        if len(r) > max(ci, gi) and r[ci] == value:
            g = num(r[gi])
            if g is not None:
                vals.append(g)
    return sum(vals) / len(vals) if vals else None


def analyse(path, ia, ib):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    ra, rb = rows[ia], rows[ib]
    ga, gb = num(ra[gi]), num(rb[gi])

    if ga is not None and gb is not None:
        better = "a" if ga <= gb else "b"
    elif ga is not None:
        better = "a"
    elif gb is not None:
        better = "b"
    else:
        better = "a"

    cands = []
    for ci, name in enumerate(header):
        if ci == gi or name.endswith("X"):
            continue
        va, vb = ra[ci], rb[ci]
        if va == vb or va == "?" or vb == "?":
            continue
        ma = group_mean(rows, ci, gi, va)
        mb = group_mean(rows, ci, gi, vb)
        if ma is None or mb is None:
            continue
        # does the better row's value tend toward lower bills?
        gap = (mb - ma) if better == "a" else (ma - mb)
        cands.append((gap, name, va, vb, ma, mb))
    cands.sort(reverse=True)
    supporting = [c for c in cands if c[0] > 0][:3]

    reasons = [{"column": "Aws-theano-", "a": ra[gi], "b": rb[gi]}]
    for gap, name, va, vb, ma, mb in supporting:
        reasons.append({"column": name, "a": va, "b": vb})

    chosen, other = ("a", "b") if better == "a" else ("b", "a")
    print(f"Compare row {ia} (a) with row {ib} (b) on training bill (lower is better).")
    print(f"Row a bill: {ra[gi]}   Row b bill: {rb[gi]}")
    print(f"Launch row {ia if better == 'a' else ib} ({chosen}); it has the lower bill.")
    if supporting:
        print("Settings that differ and, across all runs in the data, go with lower bills for the chosen config:")
        for gap, name, va, vb, ma, mb in supporting:
            print(f"  {name}: a={va} (avg bill {ma:.4g}), b={vb} (avg bill {mb:.4g})")
    return {"better": better, "reasons": reasons}


def main():
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    result = analyse(path, ia, ib)
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main()
