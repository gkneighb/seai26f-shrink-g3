import sys, csv, math, json


def load(path, only=None):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    if only:
        rows = [rows[i] for i in only if 0 <= i < len(rows)]
        idx = only
    else:
        idx = list(range(len(rows)))
    return header, rows, idx


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def run(path, only=None):
    header, rows, idx = load(path, only)
    ncol = len(header)
    gcols = [i for i, h in enumerate(header) if h.endswith("+")]
    fcols = [i for i, h in enumerate(header)
             if i not in gcols and h[:1].isupper() and not h.endswith("X")]
    n = len(rows)
    feats, scores = [], []
    mx = [1e-9] * ncol
    preds = []
    flagged = []
    k = 5
    for t, row in enumerate(rows):
        v = {}
        for c in fcols:
            x = num(row[c]) if c < len(row) else None
            v[c] = math.log1p(max(x, 0)) if x is not None else None
        for c in fcols:
            if v[c] is not None and v[c] > mx[c]:
                mx[c] = v[c]
        pred = 0.0
        if t >= 10:
            ds = []
            for j, fv in enumerate(feats):
                d = 0.0
                m = 0
                for c in fcols:
                    a, b = v[c], fv[c]
                    if a is None or b is None:
                        continue
                    d += ((a - b) / mx[c]) ** 2
                    m += 1
                d = d / m if m else 9
                ds.append((d, j))
            ds.sort()
            top = ds[:k]
            w = [1.0 / (d + 0.01) for d, _ in top]
            pred = sum(wi * scores[j] for wi, (_, j) in zip(w, top)) / sum(w)
            if len(preds) >= 8:
                s = sorted(preds)
                thr = s[int(len(s) * 0.75)]
                if pred > 0 and pred >= thr and len(flagged) < max(1, int(0.3 * n)):
                    flagged.append(idx[t])
        preds.append(pred)
        sc = 0.0
        for g in gcols:
            x = num(row[g]) if g < len(row) else None
            sc += x if x else 0
        feats.append(v)
        scores.append(sc)
    print("Rows seen:", n, "flagged as likely smelly (LM+/FE+):", len(flagged))
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    only = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    run(sys.argv[1], only)
