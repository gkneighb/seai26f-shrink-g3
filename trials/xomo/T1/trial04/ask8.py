import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def classify(header):
    inputs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        elif h != "DATA":
            inputs.append(i)
    return inputs, goals


def parse(header, data):
    table = []
    for r in data:
        row = []
        for i, h in enumerate(header):
            v = r[i].strip() if i < len(r) else "?"
            if v == "?" or v == "":
                row.append(None)
            elif h[0].isupper():
                try:
                    row.append(float(v))
                except ValueError:
                    row.append(None)
            else:
                row.append(v)
        table.append(row)
    return table


def main(argv):
    header, data = load(argv[1])
    table = parse(header, data)
    inputs, goals = classify(header)
    risk_i = header.index("RISKS-")
    target = int(argv[2]) if len(argv) > 2 else 0
    n = len(table)

    risks = sorted(r[risk_i] for r in table if r[risk_i] is not None)
    cut_n = max(1, len(risks) // 4)
    cutoff = risks[-cut_n]
    row = table[target]
    cur = row[risk_i]
    print(f"Row {target}: RISKS- = {cur}; riskiest quarter starts at RISKS- >= {cutoff}")
    if cur is None or cur < cutoff:
        print("This plan is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    # column ranges and candidate values
    rng = {}
    vals = {}
    for i in inputs:
        col = [r[i] for r in table if r[i] is not None]
        vals[i] = sorted(set(col), key=lambda x: (str(type(x)), x))
        if col and isinstance(col[0], float):
            rng[i] = (max(col) - min(col)) or 1.0
        else:
            rng[i] = 1.0

    pool = [r for k, r in enumerate(table) if k != target and r[risk_i] is not None]
    K = 7

    def dist(a, b):
        s = 0.0
        for i in inputs:
            x, y = a[i], b[i]
            if x is None or y is None:
                d = 0.5
            elif isinstance(x, float):
                d = abs(x - y) / rng[i]
            else:
                d = 0.0 if x == y else 1.0
            s += d * d
        return s

    def predict(cand):
        ds = sorted(((dist(cand, r), r[risk_i]) for r in pool), key=lambda t: t[0])[:K]
        return sum(v for _, v in ds) / len(ds)

    cand = list(row)
    base = predict(cand)
    changed = {}
    while base >= cutoff and len(changed) < len(inputs):
        best = None
        for i in inputs:
            if i in changed:
                continue
            for v in vals[i]:
                if v == cand[i]:
                    continue
                trial = list(cand)
                trial[i] = v
                p = predict(trial)
                if p < base - 1e-12:
                    cost = abs(v - row[i]) / rng[i] if isinstance(v, float) and row[i] is not None else 1.0
                    key = (p, cost)
                    if best is None or key < best[0]:
                        best = (key, i, v, p)
        if best is None:
            break
        _, i, v, p = best
        cand[i] = v
        changed[i] = v
        base = p

    # prune unnecessary changes
    for i in list(changed):
        trial = list(cand)
        trial[i] = row[i]
        if predict(trial) < cutoff and base < cutoff:
            cand = trial
            del changed[i]
            base = predict(cand)

    out = {}
    for i, v in changed.items():
        out[header[i]] = int(v) if isinstance(v, float) and v == int(v) else v
    if out:
        print(f"Smallest change found (estimated RISKS- {base:.2f}, below {cutoff}):"
              if base < cutoff else
              f"Best change found (estimated RISKS- {base:.2f}, may not clear {cutoff}):")
        for k, v in out.items():
            old = row[header.index(k)]
            print(f"  {k}: {old} -> {v}")
    else:
        print("No change found that lowers risk.")
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main(sys.argv)
