import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def run(path):
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    feat = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    # determine numeric columns from the header-agnostic parse of the whole column type
    numeric = {}
    for i in feat:
        vals = [r[i] for r in rows if i < len(r) and r[i] != "?"]
        numeric[i] = all(tofloat(v) is not None for v in vals)

    hist = []  # (features, goal)
    lo = {}
    hi = {}
    flagged = []
    K = 5
    WARM = 8
    for n, r in enumerate(rows):
        x = {}
        for i in feat:
            v = r[i] if i < len(r) else "?"
            if v == "?":
                x[i] = None
            elif numeric[i]:
                x[i] = tofloat(v)
            else:
                x[i] = v
        # decide using history only
        if len(hist) >= WARM:
            def dist(a, b):
                d = 0.0
                for i in feat:
                    p, q = a[i], b[i]
                    if p is None or q is None:
                        d += 0.25
                    elif numeric[i]:
                        rng = hi[i] - lo[i]
                        d += ((p - q) / rng) ** 2 if rng > 0 else 0.0
                    else:
                        d += 0.0 if p == q else 1.0
                return d
            ds = sorted(((dist(x, h[0]), h[1]) for h in hist), key=lambda t: t[0])[:K]
            w = [1.0 / (d + 1e-3) for d, _ in ds]
            pred = sum(wi * g for wi, (_, g) in zip(w, ds)) / sum(w)
            gs = sorted(h[1] for h in hist)
            thr = gs[max(0, int(len(gs) * 0.25) - 1)] if len(gs) >= 4 else gs[0]
            thr = gs[int(len(gs) * 0.25)]
            if pred <= thr:
                flagged.append(n)
        # now reveal goal
        g = tofloat(r[gi]) if gi < len(r) else None
        if g is not None:
            hist.append((x, g))
            for i in feat:
                if numeric[i] and x[i] is not None:
                    lo[i] = min(lo.get(i, x[i]), x[i])
                    hi[i] = max(hi.get(i, x[i]), x[i])
    print(f"Rows seen: {len(rows)}; flagged as likely cheap: {len(flagged)}")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    run(sys.argv[1])


if __name__ == "__main__":
    main()
