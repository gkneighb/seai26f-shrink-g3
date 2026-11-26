import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def run(path):
    header, raw = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = [i for i, h in enumerate(header) if h.endswith("X")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    data = []
    for row in raw:
        x = [num(row[i]) if i < len(row) else None for i in feats]
        s = 0.0
        for g in goals:
            v = num(row[g]) if g < len(row) else None
            v = v or 0.0
            s += v if header[g].endswith("+") else -v
        data.append((x, s))

    lo = [None] * len(feats)
    hi = [None] * len(feats)
    hist = []
    preds = []
    flagged = []
    K = 7
    WARM = 8
    for n, (x, s) in enumerate(data):
        if len(hist) >= WARM:
            def dist(a, b):
                d = 0.0
                for j in range(len(feats)):
                    if a[j] is None or b[j] is None or lo[j] is None:
                        continue
                    rng = hi[j] - lo[j]
                    if rng > 0:
                        d += abs(a[j] - b[j]) / rng
                return d
            ds = sorted(((dist(x, h[0]), h[1]) for h in hist), key=lambda t: t[0])
            near = ds[:K]
            wsum = sum(1.0 / (1e-6 + d) for d, _ in near)
            pred = sum(sc / (1e-6 + d) for d, sc in near) / wsum
            if len(preds) >= 4:
                sp = sorted(preds)
                thr = sp[int(0.75 * (len(sp) - 1))]
                if pred > 0 and pred >= thr and len(flagged) <= 0.25 * (n + 1):
                    flagged.append(n)
            preds.append(pred)
        hist.append((x, s))
        for j, v in enumerate(x):
            if v is None:
                continue
            if lo[j] is None or v < lo[j]:
                lo[j] = v
            if hi[j] is None or v > hi[j]:
                hi[j] = v

    hit = sum(data[i][1] for i in flagged)
    print(f"rows: {len(data)}, flagged: {len(flagged)}")
    if flagged:
        print(f"mean goal score of flagged: {hit / len(flagged):.3f}")
    allm = sum(s for _, s in data) / max(1, len(data))
    print(f"mean goal score overall: {allm:.3f}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
