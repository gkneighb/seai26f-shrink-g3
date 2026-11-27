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
    except (ValueError, TypeError):
        return None


def analyse(header, rows, ia, ib):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]

    def val(r, i):
        return num(rows[r][i]) if i < len(rows[r]) else None

    def score(r):
        return sum((val(r, g) or 0.0) for g in goals)

    # column ranges
    rng = {}
    for i in feats:
        vs = [num(r[i]) for r in rows if i < len(r)]
        vs = [v for v in vs if v is not None]
        if vs:
            rng[i] = (min(vs), max(vs))

    def norm(r, i):
        v = val(r, i)
        if v is None or i not in rng:
            return None
        lo, hi = rng[i]
        return 0.0 if hi == lo else (v - lo) / (hi - lo)

    sa, sb = score(ia), score(ib)
    if sa != sb:
        better = "a" if sa > sb else "b"
    else:
        # tie: nearer to the centroid of smelly rows
        smelly = [k for k in range(len(rows))
                  if sum((num(rows[k][g]) or 0.0) for g in goals if g < len(rows[k])) > 0]
        cent = {}
        for i in rng:
            vs = [norm(k, i) for k in smelly]
            vs = [v for v in vs if v is not None]
            if vs:
                cent[i] = sum(vs) / len(vs)

        def dist(r):
            d = 0.0
            for i, c in cent.items():
                v = norm(r, i)
                if v is not None:
                    d += (v - c) ** 2
            return d
        better = "a" if dist(ia) <= dist(ib) else "b"

    diffs = []
    for i in feats:
        na, nb = norm(ia, i), norm(ib, i)
        if na is None or nb is None:
            continue
        d = abs(na - nb)
        if d > 0:
            diffs.append((d, i))
    diffs.sort(key=lambda t: -t[0])
    top = diffs[:5]
    reasons = [{"column": header[i], "a": rows[ia][i], "b": rows[ib][i]}
               for _, i in top]
    return better, reasons, goals, sa, sb


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row_a row_b]")
        return
    header, rows = load(sys.argv[1])
    ia = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ib = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    better, reasons, goals, sa, sb = analyse(header, rows, ia, ib)
    name = {"a": ia, "b": ib}[better]
    print(f"Comparing row {ia} (a) and row {ib} (b).")
    for g in goals:
        print(f"  {header[g]}: a={rows[ia][g]}  b={rows[ib][g]}")
    print(f"Row {name} ({better}) is the better match for the smell goals "
          f"(goal totals: a={sa:g}, b={sb:g}).")
    print("Metrics that differ most between the two methods (what the author can act on):")
    for r in reasons:
        print(f"  {r['column']}: a={r['a']}  b={r['b']}")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
