import sys, csv, json


def load(path, rows_sel):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        data = [row for row in r if row]
    if rows_sel:
        data = [data[i] for i in rows_sel if 0 <= i < len(data)]
    return header, data


def best_interval(vals, labels):
    # vals: list of floats, labels: 0/1
    agg = {}
    for v, y in zip(vals, labels):
        t = agg.setdefault(v, [0, 0])
        t[0] += 1
        t[1] += y
    keys = sorted(agg)
    if len(keys) < 2:
        return None
    P = sum(labels)
    if P == 0:
        return None
    n = len(keys)
    cand = list(range(n)) if n <= 25 else sorted({int(i * (n - 1) / 24) for i in range(25)})
    ct = [0]
    cp = [0]
    for k in keys:
        ct.append(ct[-1] + agg[k][0])
        cp.append(cp[-1] + agg[k][1])
    best = None
    for a in cand:
        for b in cand:
            if b < a:
                continue
            if a == 0 and b == n - 1:
                continue
            tot = ct[b + 1] - ct[a]
            tp = cp[b + 1] - cp[a]
            if tp == 0:
                continue
            prec = tp / tot
            rec = tp / P
            f1 = 2 * prec * rec / (prec + rec)
            if best is None or f1 > best[0]:
                best = (f1, keys[a], keys[b], prec, rec)
    return best


def main():
    path = sys.argv[1]
    sel = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    header, data = load(path, sel)
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    labels = []
    for row in data:
        lab = 0
        for g in goals:
            try:
                if float(row[idx[g]]) == 1:
                    lab = 1
            except (ValueError, IndexError):
                pass
        labels.append(lab)
    base = sum(labels) / len(labels) if labels else 0
    print(f"Rows: {len(data)}, smelly (any of {goals}): {sum(labels)} ({base:.1%})")
    results = []
    for h in header:
        if h in goals or h.endswith("X") or not h[:1].isupper():
            continue
        vals, ys = [], []
        for row, y in zip(data, labels):
            try:
                v = float(row[idx[h]])
            except (ValueError, IndexError):
                continue
            vals.append(v)
            ys.append(y)
        if not vals:
            continue
        b = best_interval(vals, ys)
        if b:
            results.append((b, h))
    results.sort(key=lambda x: -x[0][0])
    factors = []
    print("Metrics that best separate smelly methods (range, precision, recall):")
    for (f1, lo, hi, prec, rec), h in results[:6]:
        print(f"  {h} in [{lo:g}, {hi:g}]: precision {prec:.2f} (base {base:.2f}), recall {rec:.2f}")
        factors.append({"column": h, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
