import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        num = h[0].isupper()
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, 1 if h.endswith("+") else -1))
        else:
            inputs.append((i, num))
    return inputs, goals


def tonum(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def run(path):
    header, rows = load(path)
    inputs, goals = roles(header)
    hist = []  # (features, goalvalues)
    flagged = []
    K = 5
    MIN_HIST = 8
    ncols = len(inputs)
    lo = [None] * ncols
    hi = [None] * ncols

    def feats(r):
        out = []
        for j, (i, num) in enumerate(inputs):
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                out.append(None)
            elif num:
                out.append(tonum(v))
            else:
                out.append(v)
        return out

    def gvals(r):
        out = []
        for i, d in goals:
            v = tonum(r[i]) if i < len(r) else None
            if v is None:
                return None
            out.append(v)
        return out

    for n, r in enumerate(rows):
        f = feats(r)
        decision = False
        if len(hist) >= MIN_HIST and goals:
            gl = len(goals)
            gmin = [min(h[1][k] for h in hist) for k in range(gl)]
            gmax = [max(h[1][k] for h in hist) for k in range(gl)]

            def score(g):
                s = 0.0
                for k in range(gl):
                    rng = gmax[k] - gmin[k]
                    x = (g[k] - gmin[k]) / rng if rng > 0 else 0.0
                    if goals[k][1] > 0:
                        x = 1 - x
                    s += x * x
                return (s / gl) ** 0.5

            scores = [score(h[1]) for h in hist]
            dists = []
            for h, sc in zip(hist, scores):
                d = 0.0
                for j in range(ncols):
                    a, b = f[j], h[0][j]
                    if a is None or b is None:
                        d += 0.25
                    elif inputs[j][1]:
                        rng = hi[j] - lo[j] if lo[j] is not None else 0
                        d += abs(a - b) / rng if rng > 0 else 0.0
                    else:
                        d += 0.0 if a == b else 1.0
                dists.append((d, sc))
            dists.sort(key=lambda t: t[0])
            near = dists[:K]
            pred = sum(s for _, s in near) / len(near)
            ss = sorted(scores)
            thr = ss[max(0, int(0.25 * len(ss)) - 1 + 1) - 1] if len(ss) >= 4 else ss[0]
            decision = pred <= thr
        if decision:
            flagged.append(n)
        # learn from this row afterwards
        g = gvals(r)
        for j, (i, num) in enumerate(inputs):
            if num and f[j] is not None:
                lo[j] = f[j] if lo[j] is None else min(lo[j], f[j])
                hi[j] = f[j] if hi[j] is None else max(hi[j], f[j])
        if g is not None:
            hist.append((f, g))

    print("Rows seen: %d; flagged as likely top-quarter plans: %d" % (len(rows), len(flagged)))
    print("Flagged rows (judged on arrival, using only earlier rows): %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [row numbers]")
        return
    run(sys.argv[1])


if __name__ == "__main__":
    main()
