import sys, json, csv, statistics, itertools, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fmt(v):
    return int(v) if float(v).is_integer() else v


def main():
    path = sys.argv[1]
    qrow = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, raw = load(path)
    goal = len(header) - 1
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal = i
    ign = {i for i, h in enumerate(header) if h.endswith("X")}
    inputs = [i for i in range(len(header)) if i != goal and i not in ign]
    data = [[num(c) if c is not None else None for c in r] for r in raw]
    ys = [r[goal] for r in data if r[goal] is not None]
    med = statistics.median(ys)
    q = data[qrow]
    cur = q[goal]
    print(f"Typical (median) bill: {med:.6g}")
    print(f"Row {qrow} bill: {cur}")
    if cur is None or cur < med:
        print("This config is not above typical; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    med_in = {}
    sd = {}
    for c in inputs:
        vals = [r[c] for r in data if r[c] is not None]
        med_in[c] = statistics.median(vals)
        s = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        sd[c] = s if s > 0 else 1.0
    X = []
    Y = []
    for r in data:
        if r[goal] is None:
            continue
        X.append([(r[c] if r[c] is not None else med_in[c]) for c in inputs])
        Y.append(r[goal])
    base = [(q[c] if q[c] is not None else med_in[c]) for c in inputs]
    sds = [sd[c] for c in inputs]
    K = 8

    def pred(x):
        ds = []
        for xi, y in zip(X, Y):
            d = 0.0
            for a, b, s in zip(xi, x, sds):
                t = (a - b) / s
                d += t * t
            ds.append((d, y))
        ds.sort(key=lambda t: t[0])
        w = sw = 0.0
        for d, y in ds[:K]:
            wt = 1.0 / (math.sqrt(d) + 0.1)
            w += wt * y
            sw += wt
        return w / sw

    p0 = pred(base)

    def est(x):
        return cur + pred(x) - p0

    cands = []
    for k, c in enumerate(inputs):
        vals = sorted({r[c] for r in data if r[c] is not None})
        if len(vals) > 12:
            vals = [vals[int(i * (len(vals) - 1) / 11)] for i in range(12)]
        cands.append([v for v in vals if v != base[k]])
    target = med - 0.02 * abs(med)
    best = None
    for n in (1, 2, 3):
        found = []
        for combo in itertools.combinations(range(len(inputs)), n):
            lists = [cands[k] if n < 3 else cands[k][::2] for k in combo]
            for vs in itertools.product(*lists):
                x = list(base)
                for k, v in zip(combo, vs):
                    x[k] = v
                e = est(x)
                if e < target:
                    dist = sum(abs(v - base[k]) / sds[k] for k, v in zip(combo, vs))
                    found.append((dist, e, combo, vs))
        if found:
            found.sort(key=lambda t: t[0])
            best = found[0]
            break
    if best is None:
        print("No small change found that is predicted to get under typical.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    dist, e, combo, vs = best
    changes = {header[inputs[k]]: fmt(v) for k, v in zip(combo, vs)}
    print("Smallest recommended change (estimated from nearest-neighbour model of the data):")
    for k, v in zip(combo, vs):
        print(f"  {header[inputs[k]]}: {fmt(base[k])} -> {fmt(v)}")
    print(f"Estimated bill after change: {e:.6g} (typical {med:.6g})")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
