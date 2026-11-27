import sys, csv, json
import numpy as np


def num(s):
    try:
        v = float(s)
        return int(v) if v == int(v) and "." not in s and "e" not in s.lower() else v
    except Exception:
        return s


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    keep = [i for i, r in enumerate(rows)
            if r[gi].strip() not in ("?", "")]
    y = np.array([float(rows[i][gi]) for i in keep])
    data = [rows[i] for i in keep]
    n = len(y)
    thr = np.percentile(y, 75)
    print(f"{n} runs; bill mean {y.mean():.3f}, median {np.median(y):.3f}, "
          f"max {y.max():.3f}; expensive = top quarter (>= {thr:.3f})")
    total_ss = ((y - y.mean()) ** 2).sum() or 1.0
    minsup = max(3, int(0.02 * n))
    cands = []
    for ci, name in enumerate(header):
        if ci == gi or name.endswith("X"):
            continue
        groups = {}
        for k, r in enumerate(data):
            v = r[ci].strip()
            if v == "?":
                continue
            groups.setdefault(v, []).append(k)
        if len(groups) < 2:
            continue
        ss = sum(len(g) * (y[g].mean() - y.mean()) ** 2 for g in groups.values())
        eta = ss / total_ss
        best = None
        for v, g in groups.items():
            if len(g) < minsup:
                continue
            m = y[g].mean()
            score = (m - y.mean()) * np.sqrt(len(g))
            if best is None or score > best[0]:
                best = (score, v, m, len(g), float((y[g] >= thr).mean()))
        if best:
            cands.append((eta, name, best))
    cands.sort(key=lambda c: -c[0])
    print("\nKnobs ranked by share of bill variance explained:")
    factors = []
    for eta, name, (s, v, m, cnt, share) in cands:
        print(f"  {name}: {eta*100:.1f}% ; costliest value {v} -> mean bill {m:.3f} "
              f"({cnt} runs, {share*100:.0f}% of them expensive)")
    for eta, name, (s, v, m, cnt, share) in cands:
        if len(factors) < 6 and m > y.mean() and share > 0.25 and eta > 0.01:
            factors.append({"column": name, "value": num(v)})
    if len(sys.argv) > 2:
        print("\nRequested rows:")
        for a in sys.argv[2:]:
            try:
                i = int(a)
                print(i, dict(zip(header, rows[i])))
            except Exception:
                pass
    print("\nExpensive runs are concentrated at the listed knob values above.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
