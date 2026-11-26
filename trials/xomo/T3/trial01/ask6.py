import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def main():
    path = sys.argv[1]
    ra = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rb = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    header, data = load(path)
    n = len(header)
    goals = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    inputs = [i for i, h in enumerate(header)
              if i not in goals and i not in ignore and h[:1].isupper()]

    rng = {}
    for g in goals:
        vals = [num(r[g]) for r in data if g < len(r) and num(r[g]) is not None]
        rng[g] = (min(vals), max(vals)) if vals else (0, 1)

    def norm(r, g):
        v = num(r[g]) if g < len(r) else None
        if v is None:
            return None
        lo, hi = rng[g]
        x = (v - lo) / (hi - lo) if hi > lo else 0.0
        return 1 - x if header[g].endswith("+") else x

    def score(r):
        vs = [norm(r, g) for g in goals]
        vs = [v for v in vs if v is not None]
        return sum(vs) / len(vs) if vs else 0.0

    scores = [score(r) for r in data]
    A, B = data[ra], data[rb]
    sa, sb = scores[ra], scores[rb]
    better = "a" if sa <= sb else "b"
    W, L = (A, B) if better == "a" else (B, A)

    reasons = []
    for g in goals:
        wa, wb = norm(A, g), norm(B, g)
        if wa is None or wb is None or wa == wb:
            continue
        win_better = (wa < wb) if better == "a" else (wb < wa)
        if win_better:
            reasons.append((abs(wa - wb) + 10, g))

    # input columns that drive the score
    import numpy as np
    cands = []
    for c in inputs:
        pairs = [(num(r[c]), s) for r, s in zip(data, scores) if c < len(r) and num(r[c]) is not None]
        if len(pairs) < 3:
            continue
        x = np.array([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs])
        if x.std() == 0 or y.std() == 0:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        va, vb = num(A[c]), num(B[c])
        if va is None or vb is None or va == vb:
            continue
        wv, lv = (va, vb) if better == "a" else (vb, va)
        # higher corr means higher value -> worse score; winner should be on the lower-score side
        if (wv - lv) * corr < 0:
            cands.append((abs(corr), c))
    cands.sort(reverse=True)

    chosen = [g for _, g in sorted(reasons, reverse=True)] + [c for _, c in cands[:3]]

    name = lambda x: "A" if x == "a" else "B"
    print(f"Plan {name(better)} (row {ra if better == 'a' else rb}) is recommended over plan "
          f"{name('b' if better == 'a' else 'a')}.")
    print(f"Overall normalized cost (0 best, 1 worst): plan A {sa:.3f}, plan B {sb:.3f}.")
    out = []
    for c in chosen:
        h = header[c]
        kind = "goal" if c in goals else "driver"
        print(f"- {h} ({kind}): plan A = {A[c]}, plan B = {B[c]}")
        out.append({"column": h, "a": A[c], "b": B[c]})
    print("RESULT " + json.dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main()
