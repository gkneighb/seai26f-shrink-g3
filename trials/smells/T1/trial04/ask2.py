import csv
import json
import math
import sys


def to_num(v, cmap):
    v = v.strip()
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        low = v.lower()
        if low == "true":
            return 1.0
        if low == "false":
            return 0.0
        if v not in cmap:
            cmap[v] = float(len(cmap))
        return cmap[v]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def predict_rows(header, rows, targets, k=7):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if not h.endswith("+") and not h.endswith("X")]
    cmaps = {i: {} for i in feats}
    X = []
    for r in rows:
        X.append([to_num(r[i], cmaps[i]) if i < len(r) else None for i in feats])
    # column means / stds from non-target rows
    tset = set(targets)
    train = [n for n in range(len(rows))
             if n not in tset and all(
                 goals and g < len(rows[n]) and rows[n][g].strip() not in ("?", "")
                 for g in goals)]
    means, stds = [], []
    for j in range(len(feats)):
        vals = [X[n][j] for n in train if X[n][j] is not None]
        m = sum(vals) / len(vals) if vals else 0.0
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if vals else 1.0
        means.append(m)
        stds.append(s if s > 1e-12 else 1.0)
    Z = []
    for row in X:
        Z.append([((v if v is not None else means[j]) - means[j]) / stds[j]
                  for j, v in enumerate(row)])
    Y = {n: [float(rows[n][g]) for g in goals] for n in train}
    out = {}
    for t in targets:
        if not train:
            out[t] = {header[g]: 0 for g in goals}
            continue
        dists = []
        for n in train:
            d = sum((a - b) ** 2 for a, b in zip(Z[t], Z[n]))
            dists.append((d, n))
        dists.sort(key=lambda x: x[0])
        nb = dists[:k]
        res = {}
        for gi, g in enumerate(goals):
            wsum = 0.0
            acc = 0.0
            for d, n in nb:
                w = 1.0 / (math.sqrt(d) + 1e-3)
                wsum += w
                acc += w * Y[n][gi]
            p = acc / wsum if wsum else 0.0
            res[header[g]] = round(p, 3)
        out[t] = res
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(rows)]
    else:
        targets = [n for n, r in enumerate(rows)
                   if goals and all(g < len(r) and r[g].strip() == "?" for g in goals)]
    preds = predict_rows(header, rows, targets)
    print("Guesses (probability that the method has each smell; >=0.5 means likely):")
    for t in targets:
        p = preds[t]
        lm = p.get("Is_LM+", 0)
        fe = p.get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both long method and feature envy"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {t}: Is_LM+={lm} Is_FE+={fe} -> {verdict}")
    print("RESULT " + json.dumps({"guesses": {str(t): preds[t] for t in targets}}))


if __name__ == "__main__":
    main()
