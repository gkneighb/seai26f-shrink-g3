import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def quantile(vals, q):
    s = sorted(vals)
    return s[int(q * (len(s) - 1))]


def run(path):
    header, rows = load(path)
    goal = len(header) - 1
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]
    seen = []  # (features, goal)
    flagged = []
    warm = 10
    k = 5
    for idx, row in enumerate(rows):
        x = [row[i].strip() if i < len(row) else "?" for i in feats]
        g = tofloat(row[goal]) if goal < len(row) else None
        if len(seen) >= warm:
            # running ranges from seen rows
            rng = []
            for j in range(len(feats)):
                vs = [tofloat(s[0][j]) for s in seen]
                vs = [v for v in vs if v is not None]
                rng.append((min(vs), max(vs)) if vs else (0, 0))
            dists = []
            for fx, fg in seen:
                d = 0.0
                for j in range(len(feats)):
                    a, b = tofloat(x[j]), tofloat(fx[j])
                    if a is not None and b is not None:
                        lo, hi = rng[j]
                        span = hi - lo
                        d += ((a - b) / span) ** 2 if span > 0 else 0.0
                    elif x[j] == fx[j] and x[j] != "?":
                        pass
                    else:
                        d += 0.25
                dists.append((d ** 0.5, fg))
            dists.sort(key=lambda t: t[0])
            near = dists[:k]
            w = [1.0 / (d + 1e-6) for d, _ in near]
            pred = sum(wi * gv for wi, (_, gv) in zip(w, near)) / sum(w)
            thr = quantile([s[1] for s in seen], 0.25)
            if pred <= thr:
                flagged.append(idx)
        if g is not None:
            seen.append((x, g))
    print("Rows processed: %d; flagged as likely cheap: %d" % (len(rows), len(flagged)))
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
