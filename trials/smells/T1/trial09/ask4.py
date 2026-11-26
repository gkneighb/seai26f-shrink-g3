import sys, csv, json, math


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


def run(path, only=None):
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+")]
    feat_idx = [i for i, h in enumerate(header)
                if not h.endswith(("+", "-", "X")) and h[:1].isupper()]
    d = len(feat_idx)
    idxs = list(range(len(rows)))
    if only:
        idxs = [i for i in idxs if i in set(only)]
    hist_x, hist_y, preds = [], [], []
    s1 = [0.0] * d
    s2 = [0.0] * d
    flagged = []
    K = 7
    CAP = 800
    for n, ri in enumerate(idxs):
        row = rows[ri]
        x = []
        for j in feat_idx:
            v = num(row[j]) if j < len(row) else None
            x.append(math.log1p(max(v, 0.0)) if v is not None else 0.0)
        pred = 0.0
        m = len(hist_x)
        if m >= 10:
            mu = [s1[k] / m for k in range(d)]
            sd = [math.sqrt(max(s2[k] / m - mu[k] ** 2, 0)) or 1.0 for k in range(d)]
            start = max(0, m - CAP)
            dists = []
            for h in range(start, m):
                hx = hist_x[h]
                dd = 0.0
                for k in range(d):
                    t = (x[k] - hx[k]) / sd[k]
                    dd += t * t
                dists.append((dd, hist_y[h]))
            dists.sort(key=lambda t: t[0])
            nb = dists[:K]
            wsum = sum(1.0 / (1.0 + math.sqrt(a)) for a, _ in nb)
            pred = sum(b / (1.0 + math.sqrt(a)) for a, b in nb) / wsum
        # decide flag
        flag = False
        if len(preds) >= 20 and pred > 0:
            srt = sorted(preds)
            thr = srt[int(0.75 * len(srt))]
            if pred >= thr and len(flagged) < 0.25 * (n + 1):
                flag = True
        if flag:
            flagged.append(ri)
        preds.append(pred)
        # reveal goals
        y = 0.0
        for g in goal_idx:
            v = num(row[g]) if g < len(row) else None
            y += v if v is not None else 0.0
        hist_x.append(x)
        hist_y.append(y)
        for k in range(d):
            s1[k] += x[k]
            s2[k] += x[k] * x[k]
    return flagged, len(idxs)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = None
    if len(sys.argv) > 2:
        try:
            only = [int(a) for a in sys.argv[2:]]
        except ValueError:
            only = None
    flagged, total = run(sys.argv[1], only)
    print(f"Flagged {len(flagged)} of {total} rows as likely worst offenders "
          f"(Is_LM+ / Is_FE+ smells), using an online kNN on earlier rows.")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
