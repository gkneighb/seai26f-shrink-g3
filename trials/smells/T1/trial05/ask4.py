import sys, csv, json, math


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def load(path, subset=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    if subset:
        rows = [(i, rows[i]) for i in subset if 0 <= i < len(rows)]
    else:
        rows = list(enumerate(rows))
    return header, rows


def run(path, subset=None):
    header, rows = load(path, subset)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    sign = {i: (1 if header[i].endswith("+") else -1) for i in goals}
    hist_x, hist_y, preds = [], [], []
    flagged = []
    k = 7
    warm = 12
    for n, (rid, row) in enumerate(rows):
        x = []
        for i in feats:
            v = num(row[i]) if i < len(row) else None
            x.append(v)
        # predict
        pred = None
        if len(hist_x) >= warm:
            d = len(feats)
            means, sds = [], []
            for j in range(d):
                vals = [h[j] for h in hist_x if h[j] is not None]
                m = sum(vals) / len(vals) if vals else 0.0
                s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if vals else 1.0
                means.append(m)
                sds.append(s if s > 1e-9 else 1.0)

            def z(p):
                return [((p[j] if p[j] is not None else means[j]) - means[j]) / sds[j] for j in range(d)]
            zx = z(x)
            dists = []
            for h, y in zip(hist_x, hist_y):
                zh = z(h)
                dd = sum(abs(a - b) for a, b in zip(zx, zh))
                dists.append((dd, y))
            dists.sort(key=lambda t: t[0])
            nb = dists[:k]
            wsum = sum(1.0 / (1e-6 + dd) for dd, _ in nb)
            pred = sum(y / (1e-6 + dd) for dd, y in nb) / wsum
        if pred is not None:
            if len(preds) >= warm:
                sp = sorted(preds)
                thr = sp[int(0.75 * (len(sp) - 1))]
                cap = (len(flagged) + 1) <= 0.25 * (n + 1) + 1
                if pred > thr or (pred >= thr and pred > 0 and cap):
                    if cap:
                        flagged.append(rid)
            preds.append(pred)
        # reveal goals
        y = 0.0
        for i in goals:
            v = num(row[i]) if i < len(row) else None
            if v is not None:
                y += sign[i] * v
        hist_x.append(x)
        hist_y.append(y)
    print("Flagged %d of %d arriving methods as likely smelly (LM+/FE+) offenders."
          % (len(flagged), len(rows)))
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = [int(a) for a in sys.argv[2:]]
        except ValueError:
            subset = None
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
