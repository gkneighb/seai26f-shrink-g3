import sys, csv, json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def analyse(header, rows, focus):
    gi = header.index("Aws-theano-")
    keep = []
    for i, r in enumerate(rows):
        try:
            y = float(r[gi])
        except ValueError:
            continue
        keep.append((i, r, y))
    ys = np.array([k[2] for k in keep])
    n = len(ys)
    thr = np.percentile(ys, 75)
    print(f"{n} runs; cost mean {ys.mean():.3f}, median {np.median(ys):.3f}, "
          f"max {ys.max():.3f}; expensive = cost >= {thr:.3f} (top quarter)")
    total_sse = ((ys - ys.mean()) ** 2).sum()
    cands = []
    for ci, name in enumerate(header):
        if ci == gi or name.endswith("X"):
            continue
        vals = [k[1][ci] for k in keep]
        for v in set(vals):
            if v == "?":
                continue
            mask = np.array([x == v for x in vals])
            n1 = mask.sum()
            if n1 < 3 or n1 > n - 3:
                continue
            m1, m2 = ys[mask].mean(), ys[~mask].mean()
            if m1 <= m2:
                continue
            score = n1 * (n - n1) / n * (m1 - m2) ** 2 / total_sse
            share = (ys[mask] >= thr).mean()
            cands.append((score, name, v, n1, m1, m2, share))
    cands.sort(reverse=True)
    chosen, used = [], set()
    for c in cands:
        if c[1] in used:
            continue
        used.add(c[1])
        chosen.append(c)
        if len(chosen) == 6:
            break
    print("\nSettings most associated with expensive runs:")
    for s, name, v, n1, m1, m2, share in chosen:
        print(f"- {name} = {v}: {n1} runs, mean cost {m1:.3f} vs {m2:.3f} otherwise, "
              f"{share*100:.0f}% of them expensive, explains {s*100:.1f}% of variance")
    if focus:
        print("\nRequested rows:")
        for i in focus:
            if 0 <= i < len(rows):
                print(i, dict(zip(header, rows[i])))
    return [{"column": c[1], "value": parse(c[2])} for c in chosen]


def parse(v):
    try:
        f = float(v)
        return int(f) if f == int(f) and "." not in v and "e" not in v.lower() else f
    except ValueError:
        return v


def main():
    header, rows = load(sys.argv[1])
    focus = []
    for a in sys.argv[2:]:
        try:
            focus.append(int(a))
        except ValueError:
            pass
    factors = analyse(header, rows, focus)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
