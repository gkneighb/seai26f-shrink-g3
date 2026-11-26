import sys, csv, json, math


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
    header, rows = load(path)
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and i not in ignore and h[:1].isupper()]
    nf = len(feat_idx)
    hist_x, hist_y, hist_pred = [], [], []
    s1 = [0.0] * nf
    s2 = [0.0] * nf
    cnt = [0] * nf
    flagged = []
    k = 7
    warm = 20
    for n, row in enumerate(rows):
        x = []
        for j, i in enumerate(feat_idx):
            v = num(row[i]) if i < len(row) else None
            x.append(v)
        # scales
        mean = [s1[j] / cnt[j] if cnt[j] else 0.0 for j in range(nf)]
        std = []
        for j in range(nf):
            if cnt[j] > 1:
                var = s2[j] / cnt[j] - mean[j] ** 2
                std.append(math.sqrt(var) if var > 1e-12 else 1.0)
            else:
                std.append(1.0)
        xs = [((x[j] if x[j] is not None else mean[j]) - mean[j]) / std[j] for j in range(nf)]
        pred = None
        if n >= warm:
            ds = []
            for hx, hy in zip(hist_x, hist_y):
                d = 0.0
                for j in range(nf):
                    hv = hx[j] if hx[j] is not None else mean[j]
                    t = (hv - mean[j]) / std[j] - xs[j]
                    d += t * t
                ds.append((d, hy))
            ds.sort(key=lambda t: t[0])
            kk = ds[:k]
            w = [1.0 / (math.sqrt(d) + 0.5) for d, _ in kk]
            pred = sum(wi * y for wi, (_, y) in zip(w, kk)) / sum(w)
            g = sum(1 for p in hist_pred if p is not None and p > pred)
            e = sum(1 for p in hist_pred if p is not None and p == pred)
            m = sum(1 for p in hist_pred if p is not None)
            if m >= 10 and (g + 0.5 * e) / m < 0.25:
                flagged.append(n)
        # reveal goals
        y = 0.0
        for gi in goal_idx:
            v = num(row[gi]) if gi < len(row) else None
            if v is not None:
                y += v if header[gi].endswith("+") else -v
        hist_x.append(x)
        hist_y.append(y)
        hist_pred.append(pred)
        for j in range(nf):
            if x[j] is not None:
                s1[j] += x[j]
                s2[j] += x[j] ** 2
                cnt[j] += 1
    print("Rows seen: %d, flagged as likely worst offenders: %d" % (len(rows), len(flagged)))
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
