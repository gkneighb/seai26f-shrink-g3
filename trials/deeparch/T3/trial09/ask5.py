import sys, csv, json, math
import numpy as np


def num(s):
    try:
        f = float(s)
        return int(f) if f == int(f) else f
    except Exception:
        return s


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def analyse(header, rows, picks):
    goal = "Aws-theano-"
    gi = header.index(goal)
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    idx = [i for i, r in enumerate(rows) if len(r) > gi and r[gi].strip() not in ("?", "")]
    y = np.array([float(rows[i][gi]) for i in idx])
    n = len(y)
    print(f"{n} runs with a bill; mean {y.mean():.2f}, median {np.median(y):.2f}, "
          f"min {y.min():.2f}, max {y.max():.2f}")
    q = np.percentile(y, 75)
    exp = y >= q
    print(f"Expensive = bill >= {q:.2f} (top quartile, {exp.sum()} runs)")
    sd = y.std() or 1.0
    cands = []
    for c, h in enumerate(header):
        if c == gi or c in ignore:
            continue
        vals = [rows[i][c].strip() if c < len(rows[i]) else "?" for i in idx]
        for v in sorted(set(vals) - {"?"}):
            m = np.array([x == v for x in vals])
            k = m.sum()
            if k < 5 or n - k < 5:
                continue
            d = y[m].mean() - y[~m].mean()
            t = d / sd * math.sqrt(k * (n - k) / n)
            cands.append((t, h, v, k, y[m].mean(), exp[m].mean()))
    cands.sort(key=lambda z: -z[0])
    best = {}
    for c in cands:
        if c[1] not in best and c[0] > 2:
            best[c[1]] = c
    chosen = list(best.values())[:6]
    print("\nSettings associated with expensive runs:")
    for t, h, v, k, mean, frac in chosen:
        print(f"  {h} = {v}: {k} runs, mean bill {mean:.2f}, "
              f"{frac*100:.0f}% of them expensive (baseline 25%), score {t:.1f}")
    if not chosen:
        print("  No single setting stands out clearly.")
    if picks:
        print("\nRequested rows:")
        for p in picks:
            if 0 <= p < len(rows):
                r = rows[p]
                print(f"  row {p}: bill {r[gi]}; " +
                      ", ".join(f"{h}={r[i]}" for i, h in enumerate(header) if i != gi and i < len(r)))
    factors = [{"column": h, "value": num(v)} for _, h, v, *_ in chosen]
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [rows]")
        return
    picks = []
    for a in sys.argv[2:]:
        try:
            picks.append(int(a))
        except ValueError:
            pass
    header, rows = load(sys.argv[1])
    analyse(header, rows, picks)


if __name__ == "__main__":
    main()
