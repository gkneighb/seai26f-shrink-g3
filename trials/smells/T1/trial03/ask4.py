import sys
import csv
import json
import math


def tf(v):
    if v is None:
        return 0.0
    return math.copysign(math.log1p(abs(v)), v)


def parse(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    feats, goals, ignore = [], [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            ignore.append(i)
        elif h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    data = []
    for r in rows:
        def num(i):
            if i >= len(r):
                return None
            s = r[i].strip()
            if s == "?" or s == "":
                return None
            try:
                return float(s)
            except ValueError:
                return None
        x = [tf(num(i)) for i in feats]
        g = 0.0
        for i in goals:
            v = num(i)
            sign = -1.0 if header[i].endswith("-") else 1.0
            g += sign * (v if v is not None else 0.0)
        data.append((x, g))
    return header, data


def predict(hist, x, lo, hi, k=7):
    d = len(x)
    ds = []
    for hx, g in hist:
        s = 0.0
        for j in range(d):
            r = hi[j] - lo[j]
            if r > 0:
                diff = (hx[j] - x[j]) / r
                s += diff * diff
        ds.append((s, g))
    ds.sort(key=lambda t: t[0])
    nb = ds[:k]
    w = [1.0 / (math.sqrt(s) + 0.05) for s, _ in nb]
    return sum(wi * g for wi, (_, g) in zip(w, nb)) / sum(w)


def run(path, show):
    header, data = parse(path)
    if not data:
        print("No rows.")
        print("RESULT " + json.dumps({"flagged": []}))
        return
    d = len(data[0][0])
    lo = [float("inf")] * d
    hi = [float("-inf")] * d
    hist, preds, flagged = [], [], []
    warm = 12
    for idx, (x, g) in enumerate(data):
        if hist:
            pred = predict(hist, x, lo, hi)
        else:
            pred = 0.0
        flag = False
        if len(hist) >= warm and preds:
            sp = sorted(preds)
            q = sp[min(len(sp) - 1, int(0.75 * len(sp)))]
            cap = 0.25 * (idx + 1) + 1
            if pred > 0 and pred >= q and len(flagged) < cap:
                flag = True
        if flag:
            flagged.append(idx)
        if hist:
            preds.append(pred)
        if idx in show:
            print("row %d: predicted score %.3f, flagged=%s" % (idx, pred, flag))
        hist.append((x, g))
        for j in range(d):
            lo[j] = min(lo[j], x[j])
            hi[j] = max(hi[j], x[j])
    print("Rows seen: %d, flagged as likely smelly (LM+/FE+): %d" % (len(data), len(flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    show = set()
    for a in sys.argv[2:]:
        try:
            show.add(int(a))
        except ValueError:
            pass
    run(sys.argv[1], show)


if __name__ == "__main__":
    main()
