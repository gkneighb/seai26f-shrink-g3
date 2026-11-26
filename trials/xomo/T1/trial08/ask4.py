import sys, csv, math, json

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

def setup(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return feats, goals

def run(path):
    header, rows = load(path)
    feats, goals = setup(header)
    isnum = {i: header[i][:1].isupper() for i in feats}
    # features: numeric ones that parse, symbols
    X = []
    for r in rows:
        r = r + ["?"] * (len(header) - len(r))
        fv = []
        for i in feats:
            v = r[i].strip()
            if v == "?" or v == "":
                fv.append(None)
            elif isnum[i]:
                fv.append(num(v))
            else:
                fv.append(v)
        gv = []
        for i in goals:
            v = r[i].strip()
            gv.append(num(v) if v not in ("?", "") else None)
        X.append((fv, gv))

    nf = len(feats)
    hist = []  # (fv, gv, score)
    fmin = [None] * nf
    fmax = [None] * nf
    gmin = [None] * len(goals)
    gmax = [None] * len(goals)
    thr = None
    CAP = 1500
    flagged = []
    since = 0

    def gscore(gv):
        t = 0.0
        c = 0
        for j, v in enumerate(gv):
            if v is None or gmin[j] is None:
                continue
            rng = gmax[j] - gmin[j]
            z = (v - gmin[j]) / rng if rng > 0 else 0.0
            z = min(1.0, max(0.0, z))
            t += z * z
            c += 1
        return math.sqrt(t / c) if c else 0.5

    def refresh():
        nonlocal thr
        for j in range(len(goals)):
            vals = [h[1][j] for h in hist if h[1][j] is not None]
            if vals:
                gmin[j], gmax[j] = min(vals), max(vals)
        for k in range(nf):
            if not isnum[feats[k]]:
                continue
            vals = [h[0][k] for h in hist if isinstance(h[0][k], float)]
            if vals:
                fmin[k], fmax[k] = min(vals), max(vals)
        for idx, h in enumerate(hist):
            hist[idx] = (h[0], h[1], gscore(h[1]))
        sc = sorted(h[2] for h in hist)
        thr = sc[max(0, int(len(sc) * 0.25) - 1)]

    def dist(a, b):
        d = 0.0
        for k in range(nf):
            x, y = a[k], b[k]
            if x is None or y is None:
                d += 0.1
            elif isnum[feats[k]]:
                rng = (fmax[k] - fmin[k]) if fmin[k] is not None else 0
                if rng > 0:
                    t = (x - y) / rng
                    d += t * t
            else:
                if x != y:
                    d += 1.0
        return d

    for n, (fv, gv) in enumerate(X):
        if len(hist) >= 12 and thr is not None:
            k = 7
            ds = sorted(((dist(fv, h[0]), h[2]) for h in hist), key=lambda t: t[0])[:k]
            frac = sum(1 for d, s in ds if s <= thr) / len(ds)
            if frac >= 0.4:
                flagged.append(n)
        hist.append((fv, gv, 0.5))
        if len(hist) > CAP:
            hist.pop(0)
        since += 1
        if thr is None or since >= 25 or len(hist) < 60:
            refresh()
            since = 0
        else:
            hist[-1] = (fv, gv, gscore(gv))

    print("Rows seen: %d; flagged as likely top-quarter plans: %d" % (len(X), len(flagged)))
    print("Flagged rows (decided on arrival, before goals were known): %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))

if __name__ == "__main__":
    run(sys.argv[1])
