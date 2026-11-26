import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def roles(header):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X") or h == "DATA":
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            inputs.append(i)
    return inputs, goals


def main():
    path = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, raw = load(path)
    inputs, goals = roles(header)
    ri = header.index("RISKS-")
    numeric = {i: header[i][0].isupper() for i in inputs}

    data = []
    for r in raw:
        row = {}
        for i in inputs + [ri]:
            v = r[i].strip() if i < len(r) else "?"
            if v == "?":
                row[i] = None
            elif numeric.get(i, True):
                row[i] = num(v)
            else:
                row[i] = v
        data.append(row)

    risks = sorted(d[ri] for d in data if d[ri] is not None)
    cut = risks[min(len(risks) - 1, int(len(risks) * 0.75))]
    target = data[idx]
    print("Rows: %d, riskiest quarter threshold RISKS- >= %.4g" % (len(data), cut))
    print("Row %d RISKS- = %s" % (idx, target[ri]))
    if target[ri] is None or target[ri] < cut:
        print("This row is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    rng = {}
    cands = {}
    for i in inputs:
        if numeric[i]:
            vals = sorted(set(d[i] for d in data if d[i] is not None))
            rng[i] = (vals[-1] - vals[0]) or 1.0 if vals else 1.0
            if len(vals) > 12:
                vals = [vals[int(k * (len(vals) - 1) / 11)] for k in range(12)]
            cands[i] = vals
        else:
            cands[i] = sorted(set(d[i] for d in data if d[i] is not None))
            rng[i] = 1.0

    others = [d for k, d in enumerate(data) if k != idx and d[ri] is not None]

    def dist(a, b):
        s = 0.0
        for i in inputs:
            x, y = a[i], b[i]
            if x is None or y is None:
                s += 0.25
            elif numeric[i]:
                s += ((x - y) / rng[i]) ** 2
            else:
                s += 0.0 if x == y else 1.0
        return s

    K = 7

    def predict(row):
        ds = sorted(((dist(row, o), o[ri]) for o in others), key=lambda t: t[0])[:K]
        return sum(v for _, v in ds) / len(ds)

    cur = dict(target)
    changes = {}
    base = predict(cur)
    print("Predicted baseline risk: %.4g" % base)

    def mag(i, v):
        if cur[i] is None:
            return 1.0
        if numeric[i]:
            return abs(v - cur[i]) / rng[i]
        return 1.0

    for step in range(6):
        opts = []
        for i in inputs:
            if i in changes:
                continue
            for v in cands[i]:
                if v == cur[i]:
                    continue
                t = dict(cur)
                t[i] = v
                opts.append((predict(t), mag(i, v), i, v))
        if not opts:
            break
        good = [o for o in opts if o[0] < cut]
        if good:
            p, m, i, v = min(good, key=lambda o: (o[1], o[0]))
        else:
            p, m, i, v = min(opts, key=lambda o: o[0])
        cur[i] = v
        changes[i] = v
        if p < cut:
            break

    final = predict(cur)
    out = {}
    for i, v in changes.items():
        if numeric[i] and float(v).is_integer():
            v = int(v)
        out[header[i]] = v
        print("Change %s: %s -> %s" % (header[i], raw[idx][i], v))
    print("Predicted risk after change: %.4g (threshold %.4g)" % (final, cut))
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
