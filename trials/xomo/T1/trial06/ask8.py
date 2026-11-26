import csv, sys, json, math, itertools


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def main(path, idx):
    header, data = load(path)
    n = len(header)
    isnum = [h[0].isupper() for h in header]
    goals = [i for i, h in enumerate(header) if h[-1] in "+-"]
    ignore = [i for i, h in enumerate(header) if h[-1] == "X"]
    inputs = [i for i in range(n) if i not in goals and i not in ignore]
    risk_i = header.index("RISKS-")

    def conv(i, v):
        v = v.strip()
        if v == "?" or v == "":
            return None
        if isnum[i]:
            try:
                return float(v)
            except ValueError:
                return None
        return v

    tab = [[conv(i, r[i]) if i < len(r) else None for i in range(n)] for r in data]
    risks = [r[risk_i] for r in tab]
    valid = [x for x in risks if x is not None]
    q = math.ceil(len(valid) / 4)
    cut = sorted(valid, reverse=True)[q - 1]
    if idx < 0 or idx >= len(tab):
        idx = 0
    target = tab[idx]
    cur = target[risk_i]
    print(f"Row {idx}: RISKS- = {cur}; riskiest quarter starts at RISKS- >= {cut}")

    rng = {}
    for i in inputs:
        if isnum[i]:
            vals = [r[i] for r in tab if r[i] is not None]
            rng[i] = (max(vals) - min(vals)) or 1.0 if vals else 1.0

    train = [r for k, r in enumerate(tab) if k != idx and r[risk_i] is not None]

    def dist(a, b):
        s = 0.0
        for i in inputs:
            x, y = a[i], b[i]
            if x is None or y is None:
                s += 0.25
            elif isnum[i]:
                s += ((x - y) / rng[i]) ** 2
            elif x != y:
                s += 1
        return math.sqrt(s)

    K = 7

    def predict(row):
        ds = sorted((dist(row, t), t[risk_i]) for t in train)[:K]
        w = [1 / (d + 1e-3) for d, _ in ds]
        return sum(wi * r for wi, (_, r) in zip(w, ds)) / sum(w)

    base_pred = predict(target)
    print(f"Surrogate-predicted risk of current plan: {base_pred:.2f}")

    cands = {}
    for i in inputs:
        vals = sorted({r[i] for r in tab if r[i] is not None})
        if len(vals) > 8:
            step = (len(vals) - 1) / 7
            vals = [vals[round(k * step)] for k in range(8)]
        vals = [v for v in vals if v != target[i]]
        if vals:
            cands[i] = vals

    def apply(ch):
        r = list(target)
        for i, v in ch:
            r[i] = v
        return r

    singles = []
    for i, vs in cands.items():
        for v in vs:
            singles.append((predict(apply([(i, v)])), ((i, v),)))
    singles.sort(key=lambda x: x[0])
    best = singles[0] if singles else (base_pred, ())
    chosen = None
    if singles and singles[0][0] < cut:
        chosen = singles[0]
    else:
        topcols = []
        for _, ch in singles:
            if ch[0][0] not in topcols:
                topcols.append(ch[0][0])
        for size, ncols in ((2, 9), (3, 6), (4, 6)):
            cols = topcols[:ncols]
            res = []
            for combo in itertools.combinations(cols, size):
                for vs in itertools.product(*[cands[c] for c in combo]):
                    ch = tuple(zip(combo, vs))
                    res.append((predict(apply(ch)), ch))
            if not res:
                continue
            res.sort(key=lambda x: x[0])
            if res[0][0] < best[0]:
                best = res[0]
            if res[0][0] < cut:
                chosen = res[0]
                break
    if chosen is None:
        chosen = best

    pred, ch = chosen
    changes = {header[i]: v for i, v in ch}
    print("Recommended smallest change:")
    for i, v in ch:
        print(f"  {header[i]}: {target[i]} -> {v}")
    print(f"Surrogate-predicted risk after change: {pred:.2f}"
          + ("" if pred < cut else " (still not clearly below the riskiest quarter)"))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    p = sys.argv[1]
    r = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    main(p, r)
