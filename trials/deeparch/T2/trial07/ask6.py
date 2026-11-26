import sys
import json

from ask1 import load, to_num
from ask2 import build, feature_stats, vectorize, predict
from ask5 import analyze

GOAL = "Aws-theano-"


def bill_of(rows, gi, fidx, stats, train, i):
    r = rows[i]
    y = to_num(r[gi]) if gi < len(r) else None
    if y is not None:
        return y, False
    p = predict(train, vectorize(r, fidx, stats))
    return p, True


def in_factor(f, v):
    if v is None:
        return False
    if "value" in f:
        return v == f["value"]
    return f["lo"] <= v <= f["hi"]


def explain(path, a, b):
    header, rows, gi, fidx = build(path)
    stats = feature_stats(rows, fidx)
    train_idx = {}
    for i, r in enumerate(rows):
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None:
            train_idx[i] = (vectorize(r, fidx, stats), y)

    def get(i):
        train = [t for k, t in train_idx.items() if k != i]
        return bill_of(rows, gi, fidx, stats, train, i)

    ba, pa = get(a)
    bb, pb = get(b)
    label = lambda p: "predicted" if p else "actual"
    print(f"Row a ({a}): {label(pa)} bill {ba:.4f}")
    print(f"Row b ({b}): {label(pb)} bill {bb:.4f}")
    better = "a" if ba <= bb else "b"
    worse_i = b if better == "a" else a
    better_i = a if better == "a" else b
    print(f"Launch row {better_i} (row {better}): lower expected bill; "
          f"saves {abs(ba - bb):.4f} versus row {worse_i}.")

    print("--- Factor analysis ---")
    factors = analyze(path)
    reasons = []
    for f in factors:
        j = header.index(f["column"])
        ra, rb = rows[a], rows[b]
        va = to_num(ra[j]) if j < len(ra) else None
        vb = to_num(rb[j]) if j < len(rb) else None
        ia, ib = in_factor(f, va), in_factor(f, vb)
        if ia == ib:
            continue
        worse_in = ia if better == "b" else ib
        if worse_in:
            reasons.append({"column": f["column"], "a": ra[j], "b": rb[j]})
            print(f"  {f['column']}: row a={ra[j]}, row b={rb[j]} "
                  f"(the range linked to expensive runs hits row {worse_i})")
    if not reasons:
        diffs = []
        for j in fidx:
            ra, rb = rows[a], rows[b]
            va = to_num(ra[j]) if j < len(ra) else None
            vb = to_num(rb[j]) if j < len(rb) else None
            if va is None or vb is None or va == vb:
                continue
            sd = stats[j][1]
            diffs.append((abs(va - vb) / sd, header[j], ra[j], rb[j]))
        diffs.sort(reverse=True)
        for _, name, xa, xb in diffs[:3]:
            reasons.append({"column": name, "a": xa, "b": xb})
            print(f"  {name}: row a={xa}, row b={xb} (largest difference between the configs)")
    return better, reasons


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    better, reasons = explain(sys.argv[1], a, b)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
