import sys
import json
from ask1 import load, to_num

GOAL = "Aws-theano-"


def run(path, k=5, warmup=8):
    header, rows = load(path)
    gi = header.index(GOAL)
    cols = [j for j in range(len(header)) if j != gi]
    lo = {j: None for j in cols}
    hi = {j: None for j in cols}
    hist = []  # (features, goal)
    flagged = []
    for i, r in enumerate(rows):
        f = {}
        for j in cols:
            x = to_num(r[j]) if j < len(r) else None
            f[j] = x
            if x is not None:
                lo[j] = x if lo[j] is None else min(lo[j], x)
                hi[j] = x if hi[j] is None else max(hi[j], x)
        if len(hist) >= warmup:
            goals = sorted(g for _, g in hist)
            thr = goals[max(0, (len(goals) - 1) // 4)]
            ds = []
            for hf, g in hist:
                d = 0.0
                for j in cols:
                    a, b = f[j], hf[j]
                    if a is None or b is None:
                        d += 0.25
                    else:
                        rng = (hi[j] - lo[j]) or 1.0
                        d += ((a - b) / rng) ** 2
                ds.append((d ** 0.5, g))
            ds.sort(key=lambda t: t[0])
            ds = ds[:k]
            w = [1.0 / (d + 1e-3) for d, _ in ds]
            pred = sum(wi * g for wi, (_, g) in zip(w, ds)) / sum(w)
            if pred <= thr:
                flagged.append(i)
        v = to_num(r[gi]) if gi < len(r) else None
        if v is not None:
            hist.append((f, v))
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    flagged = run(sys.argv[1])
    print("Rows flagged as likely cheap (predicted best quarter): %d" % len(flagged))
    print(" ".join(str(x) for x in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
