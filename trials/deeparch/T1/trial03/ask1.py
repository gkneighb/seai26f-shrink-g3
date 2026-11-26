import csv
import json
import sys
import statistics


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r and any(c.strip() for c in r)]
    return [h.strip() for h in header], rows


def parse_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def analyse(path, subset=None):
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    cands = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        v = parse_num(r[gi])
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
    q = statistics.quantiles(vals, n=4) if len(vals) >= 2 else [vals[0]] * 3
    q1, q3 = q[0], q[2]
    iqr = q3 - q1
    print(f"Bill (lower is better): min={vals[0]:.4g} median={med:.4g} max={vals[-1]:.4g}")
    fence = q1 - 1.5 * iqr
    unusual = [c for c in cands if c[0] < fence]
    print(f"Rows unusually cheap (below Q1-1.5*IQR = {fence:.4g}): {len(unusual)}")
    print("Cheapest 5 configs:")
    top = cands[:5]
    for v, i in top:
        desc = ", ".join(f"{h}={rows[i][k].strip()}" for k, h in enumerate(header)
                         if k != gi and k < len(rows[i]))
        print(f"  row {i}: bill={v:.4g} | {desc}")
    print("RESULT " + json.dumps({"best": [i for _, i in top]}))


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
