import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def parse(header, rows):
    kinds = {}
    for h in header:
        kinds[h] = "num" if h[0].isupper() else "sym"
    data = []
    for r in rows:
        d = []
        for h, v in zip(header, r):
            v = v.strip()
            if v == "?" or v == "":
                d.append(None)
            elif kinds[h] == "num":
                try:
                    d.append(float(v))
                except ValueError:
                    d.append(None)
            else:
                d.append(v)
        data.append(d)
    return kinds, data


def main():
    path = sys.argv[1]
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    kinds, data = parse(header, rows)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h[-1] in "+-"]
    risk_i = idx["RISKS-"]
    n = len(data)
    risks = [d[risk_i] for d in data]
    valid = sorted([r for r in risks if r is not None], reverse=True)
    q = max(1, int(math.ceil(len(valid) / 4)))
    cutoff = valid[q - 1]

    inputs = [h for h in header
              if h not in goals and h[-1] != "X" and h not in ("DATA", "KLOC")]
    cols = [idx[h] for h in inputs]
    rng = {}
    vals = {}
    for c in cols:
        xs = [d[c] for d in data if d[c] is not None]
        vals[c] = sorted(set(xs), key=lambda z: (str(type(z)), z))
        if kinds[header[c]] == "num" and xs:
            rng[c] = (max(xs) - min(xs)) or 1.0
        else:
            rng[c] = 1.0

    def dist_c(c, a, b):
        if a is None or b is None:
            return 0.0
        if kinds[header[c]] == "num":
            return abs(a - b) / rng[c]
        return 0.0 if a == b else 1.0

    pool = [i for i in range(n) if i != target and data[i][risk_i] is not None]
    K = 7

    def predict(row):
        ds = []
        for i in pool:
            d = data[i]
            s = 0.0
            for c in cols:
                x = dist_c(c, row[c], d[c])
                s += x * x
            ds.append((s, d[risk_i]))
        ds.sort(key=lambda t: t[0])
        top = ds[:K]
        return sum(t[1] for t in top) / len(top)

    base = list(data[target])
    base_pred = predict(base)
    cur_risk = base[risk_i]
    print("Rows: %d; riskiest quarter = RISKS- >= %.4g (top %d rows)" % (n, cutoff, q))
    print("Row %d has RISKS- = %s (neighbour-model estimate %.4g)" % (target, cur_risk, base_pred))

    def cost(changes):
        t = 0.0
        for c, v in changes.items():
            t += dist_c(c, base[c], v)
        return t

    def apply(changes):
        r = list(base)
        for c, v in changes.items():
            r[c] = v
        return r

    cands = []
    for c in cols:
        for v in vals[c]:
            if v != base[c]:
                cands.append((c, v))

    best = None
    # single changes
    singles = []
    for c, v in cands:
        p = predict(apply({c: v}))
        singles.append((p, c, v))
        if p < cutoff:
            key = (cost({c: v}), p)
            if best is None or key < best[0]:
                best = (key, {c: v}, p)
    # pairs from promising singles
    if best is None:
        singles.sort(key=lambda t: t[0])
        top = singles[:40]
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                _, c1, v1 = top[i]
                _, c2, v2 = top[j]
                if c1 == c2:
                    continue
                ch = {c1: v1, c2: v2}
                p = predict(apply(ch))
                if p < cutoff:
                    key = (cost(ch), p)
                    if best is None or key < best[0]:
                        best = (key, ch, p)
    # greedy fallback
    if best is None:
        ch = {}
        p = base_pred
        for _ in range(6):
            bp = None
            for c, v in cands:
                if c in ch:
                    continue
                t = dict(ch)
                t[c] = v
                pp = predict(apply(t))
                if bp is None or pp < bp[0]:
                    bp = (pp, c, v)
            if bp is None:
                break
            ch[bp[1]] = bp[2]
            p = bp[0]
            if p < cutoff:
                break
        best = ((cost(ch), p), ch, p)

    changes = {}
    for c, v in best[1].items():
        if isinstance(v, float) and v == int(v):
            v = int(v)
        changes[header[c]] = v
    print("Smallest recommended change (estimated RISKS- %.4g, %s cutoff %.4g):"
          % (best[2], "below" if best[2] < cutoff else "not below", cutoff))
    for h, v in changes.items():
        old = base[idx[h]]
        if isinstance(old, float) and old == int(old):
            old = int(old)
        print("  %s: %s -> %s" % (h, old, v))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
