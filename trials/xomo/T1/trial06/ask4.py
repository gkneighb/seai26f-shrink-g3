import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, [r for r in rows[1:] if r]


def tofloat(v):
    try:
        return float(v)
    except Exception:
        return None


def run(path):
    header, data = load(path)
    goals, inputs = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, h.endswith("+")))
        else:
            inputs.append((i, h[0].isupper()))
    hist_in = []   # input vectors
    hist_g = []    # goal vectors
    flagged = []
    K = 7
    WARM = 8

    def get(row, i):
        if i >= len(row):
            return None
        v = row[i].strip()
        return None if v == "?" or v == "" else v

    for n, row in enumerate(data):
        x = []
        for i, isnum in inputs:
            v = get(row, i)
            if v is None:
                x.append(None)
            elif isnum:
                f = tofloat(v)
                x.append(f if f is not None else v)
            else:
                x.append(v)
        g = []
        for i, mx in goals:
            v = get(row, i)
            g.append(tofloat(v) if v is not None else None)

        if n >= WARM:
            # goal ranges
            lo, hi = [], []
            for j in range(len(goals)):
                vals = [h[j] for h in hist_g if h[j] is not None]
                lo.append(min(vals) if vals else 0)
                hi.append(max(vals) if vals else 1)
            scores = []
            for h in hist_g:
                s, c = 0.0, 0
                for j, (_, mx) in enumerate(goals):
                    if h[j] is None:
                        continue
                    r = hi[j] - lo[j]
                    z = (h[j] - lo[j]) / r if r else 0.0
                    if mx:
                        z = 1 - z
                    s += z
                    c += 1
                scores.append(s / c if c else 0.5)
            ss = sorted(scores)
            q = ss[max(0, int(len(ss) * 0.25) - 1)]
            # input ranges
            rng = []
            for k, (i, isnum) in enumerate(inputs):
                vals = [h[k] for h in hist_in if isinstance(h[k], float)]
                rng.append((min(vals), max(vals)) if vals else (0, 1))
            dists = []
            for idx, h in enumerate(hist_in):
                d = 0.0
                for k in range(len(inputs)):
                    a, b = x[k], h[k]
                    if a is None or b is None:
                        d += 1.0 if (a is None) != (b is None) else 0.0
                    elif isinstance(a, float) and isinstance(b, float):
                        r = rng[k][1] - rng[k][0]
                        d += ((a - b) / r) ** 2 if r else 0.0
                    else:
                        d += 0.0 if a == b else 1.0
                dists.append((d, idx))
            dists.sort()
            near = dists[:K]
            wt = tot = 0.0
            for d, idx in near:
                w = 1.0 / (d ** 0.5 + 0.05)
                tot += w
                if scores[idx] <= q:
                    wt += w
            if tot and wt / tot >= 0.5:
                flagged.append(n)
        hist_in.append(x)
        hist_g.append(g)

    print("Rows examined: %d; flagged as likely top-quarter plans: %d" % (len(data), len(flagged)))
    print("Flagged rows (decided on arrival, using only earlier rows): %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    run(sys.argv[1])


if __name__ == "__main__":
    main()
