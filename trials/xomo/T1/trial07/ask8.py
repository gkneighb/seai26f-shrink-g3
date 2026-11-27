import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def is_num(name):
    return name[0].isupper()


def main(path, idx):
    header, raw = load(path)
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    inputs = [h for h in header if h not in goals and not h.endswith("X") and h != "DATA"]
    ci = {h: i for i, h in enumerate(header)}
    ri = ci["RISKS-"]

    def val(r, h):
        v = r[ci[h]].strip() if ci[h] < len(r) else "?"
        if v == "?" or v == "":
            return None
        if is_num(h):
            try:
                return float(v)
            except ValueError:
                return None
        return v

    data = [{h: val(r, h) for h in header} for r in raw]
    risks = [d["RISKS-"] for d in data]
    valid = [i for i in range(len(data)) if risks[i] is not None]
    order = sorted(valid, key=lambda i: -risks[i])
    nq = max(1, len(order) // 4)
    thr = risks[order[nq - 1]]
    row = data[idx]
    cur = risks[idx]
    print(f"Row {idx}: RISKS- = {cur}; riskiest quarter starts at RISKS- >= {thr}")
    if cur is None or cur < thr:
        print("This plan is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    cols = [h for h in inputs if any(d[h] is not None for d in data)]
    rng = {}
    vals = {}
    for h in cols:
        vs = [d[h] for d in data if d[h] is not None]
        vals[h] = sorted(set(vs), key=lambda x: (str(type(x)), x))
        if is_num(h):
            rng[h] = (max(vs) - min(vs)) or 1.0
    train = [i for i in valid if i != idx]

    def dist(a, b):
        s = 0.0
        for h in cols:
            x, y = a[h], b[h]
            if x is None or y is None:
                s += 0.25
            elif is_num(h):
                s += ((x - y) / rng[h]) ** 2
            else:
                s += 0.0 if x == y else 1.0
        return s

    K = 7

    def pred(r):
        ds = sorted((dist(r, data[i]), risks[i]) for i in train)[:K]
        w = [1.0 / (d + 1e-3) for d, _ in ds]
        return sum(wi * v for wi, (_, v) in zip(w, ds)) / sum(w)

    base = pred(row)
    # candidate values per column (limit to ~12 spread values)
    cand = {}
    for h in cols:
        vs = vals[h]
        if len(vs) > 12:
            step = (len(vs) - 1) / 11.0
            vs = [vs[int(round(k * step))] for k in range(12)]
        cand[h] = vs

    target = thr - 1e-9
    changes = {}
    work = dict(row)
    p = base
    for _ in range(6):
        if p < target and changes:
            break
        best = None
        for h in cols:
            if h in changes:
                continue
            for v in cand[h]:
                if v == work[h]:
                    continue
                t = dict(work)
                t[h] = v
                q = pred(t)
                # prefer lowest prediction, then smaller move
                if best is None or q < best[0] - 1e-12:
                    best = (q, h, v)
        if best is None or best[0] >= p - 1e-12:
            break
        p, h, v = best
        changes[h] = v
        work[h] = v
        if p < target:
            break
    # prune unnecessary changes
    for h in list(changes):
        t = dict(work)
        t[h] = row[h]
        if pred(t) < target:
            work = t
            del changes[h]
            p = pred(work)

    print(f"Model-estimated risk before: {base:.2f}, after: {p:.2f}")
    if not changes:
        print("No single-factor recommendation found.")
    for h, v in changes.items():
        print(f"Change {h}: {row[h]} -> {v}")
    out = {h: (int(v) if isinstance(v, float) and v == int(v) else v) for h, v in changes.items()}
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    main(sys.argv[1], idx)
