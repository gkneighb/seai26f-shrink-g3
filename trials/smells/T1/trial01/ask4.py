import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def run(path):
    header, rows = load(path)
    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    fi = [i for i, h in enumerate(header)
          if not h.endswith("+") and not h.endswith("X")]
    X, Y = [], []
    flagged = []
    for n, row in enumerate(rows):
        vals = []
        for i in fi:
            v = num(row[i]) if i < len(row) else None
            if v is None:
                v = 0.0
            vals.append(v)
        decide = False
        if len(X) >= 12:
            m = len(X)
            d = len(fi)
            mean = [sum(x[j] for x in X) / m for j in range(d)]
            sd = []
            for j in range(d):
                var = sum((x[j] - mean[j]) ** 2 for x in X) / m
                sd.append(math.sqrt(var) or 1.0)
            ym = sum(Y) / m
            ysd = math.sqrt(sum((y - ym) ** 2 for y in Y) / m)
            if ysd > 0:
                w = []
                for j in range(d):
                    c = sum(((x[j] - mean[j]) / sd[j]) * (y - ym)
                            for x, y in zip(X, Y)) / (m * ysd)
                    w.append(c)

                def score(x):
                    return sum(w[j] * (x[j] - mean[j]) / sd[j] for j in range(d))

                past = sorted(score(x) for x in X)
                thr = past[int(0.75 * (len(past) - 1))]
                decide = score(vals) > thr
        if decide:
            flagged.append(n)
        X.append(vals)
        y = 0.0
        for i in gi:
            v = num(row[i]) if i < len(row) else None
            y += v if v is not None else 0.0
        Y.append(y)
    print("Flagged %d of %d rows as likely worst offenders (LM+/FE+)."
          % (len(flagged), len(rows)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
