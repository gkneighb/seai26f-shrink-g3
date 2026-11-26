import csv, sys, json

def num(x):
    try:
        return float(x)
    except Exception:
        return None

def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows

def best_for_column(vals, labels):
    idx = [i for i, v in enumerate(vals) if v is not None]
    if not idx:
        return None
    P = sum(labels[i] for i in idx)
    if P == 0:
        return None
    uniq = sorted(set(vals[i] for i in idx))
    if len(uniq) > 40:
        sv = sorted(vals[i] for i in idx)
        cands = sorted(set(sv[int(k * (len(sv) - 1) / 40)] for k in range(41)))
    else:
        cands = uniq
    mn, mx = uniq[0], uniq[-1]
    ivs = []
    for c in cands:
        ivs.append((c, mx))
        ivs.append((mn, c))
        if len(uniq) <= 40:
            ivs.append((c, c))
    best = None
    for lo, hi in set(ivs):
        tp = n = 0
        for i in idx:
            if lo <= vals[i] <= hi:
                n += 1
                tp += labels[i]
        if n == 0 or tp == 0:
            continue
        prec = tp / n
        rec = tp / P
        base = P / len(idx)
        if prec <= base or (lo == mn and hi == mx):
            continue
        f1 = 2 * prec * rec / (prec + rec)
        if best is None or f1 > best[0]:
            best = (f1, lo, hi, prec, rec, n)
    return best

def main():
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    labels = []
    for row in rows:
        l = 0
        for g in goals:
            v = num(row[g]) if g < len(row) else None
            if v is not None and v >= 1:
                l = 1
        labels.append(l)
    total = len(rows)
    pos = sum(labels)
    print(f"Rows: {total}; smelly (Is_LM+ or Is_FE+): {pos} ({100*pos/max(total,1):.1f}%)")
    results = []
    for j, h in enumerate(header):
        if j in goals or h.endswith("X"):
            continue
        vals = [num(r[j]) if j < len(r) else None for r in rows]
        b = best_for_column(vals, labels)
        if b:
            results.append((b, h))
    results.sort(key=lambda x: -x[0][0])
    factors = []
    print("Metrics that best separate smelly methods (range, precision, recall):")
    for (f1, lo, hi, prec, rec, n), h in results[:6]:
        print(f"  {h} in [{lo:g}, {hi:g}]: precision {prec:.2f}, recall {rec:.2f}, rows {n}")
        if lo == hi:
            factors.append({"column": h, "value": lo})
        else:
            factors.append({"column": h, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))

if __name__ == "__main__":
    main()
