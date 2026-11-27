import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "" or s == "?":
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
    cands = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        v = to_num(r[gi])
        if v is None:
            continue
        cands.append((v, i))
    cands.sort()
    vals = [v for v, _ in cands]
    print(f"Rows considered: {len(vals)}")
    if not vals:
        print('RESULT {"best": []}')
        return
    med = statistics.median(vals)
    if len(vals) >= 4:
        q = statistics.quantiles(vals, n=4)
        q1, q3 = q[0], q[2]
    else:
        q1 = q3 = med
    iqr = q3 - q1
    fence = q1 - 1.5 * iqr
    print(f"Bill: min={vals[0]:.4g} Q1={q1:.4g} median={med:.4g} Q3={q3:.4g} max={vals[-1]:.4g}")
    unusual = [c for c in cands if c[0] < fence]
    print(f"Rows below the low outlier fence ({fence:.4g}): {len(unusual)}")
    print("Cheapest configs (lowest training bill):")
    for v, i in cands[:5]:
        cfg = ", ".join(f"{h}={rows[i][k]}" for k, h in enumerate(header) if k != gi and k < len(rows[i]))
        print(f"  row {i}: bill={v:.4g} | {cfg}")
    best = [i for _, i in cands[:5]]
    print("RESULT " + json.dumps({"best": best}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.split(","):
                p = p.strip()
                if p.isdigit():
                    subset.add(int(p))
    analyse(sys.argv[1], subset)


if __name__ == "__main__":
    main()
