import sys, csv, json, math


def parse(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    return header, rows


def roles(header, rows):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, 1 if h.endswith("+") else -1))
            continue
        numeric = h[0].isupper()
        if numeric:
            ok = True
            for r in rows:
                if i < len(r) and r[i].strip() not in ("?", ""):
                    try:
                        float(r[i])
                    except ValueError:
                        ok = False
                        break
            if not ok:
                numeric = False
        feats.append((i, numeric))
    return feats, goals


def val(r, i, numeric):
    if i >= len(r):
        return None
    s = r[i].strip()
    if s in ("?", ""):
        return None
    if numeric:
        try:
            return float(s)
        except ValueError:
            return None
    return s


def scores(goalvals, goals):
    n = len(goalvals)
    k = len(goals)
    lo = [min(g[j] for g in goalvals) for j in range(k)]
    hi = [max(g[j] for g in goalvals) for j in range(k)]
    out = []
    for g in goalvals:
        t = 0.0
        for j in range(k):
            span = hi[j] - lo[j]
            x = (g[j] - lo[j]) / span if span > 0 else 0.0
            bad = x if goals[j][1] < 0 else 1 - x
            t += bad * bad
        out.append(math.sqrt(t / k))
    return out


def run(path):
    header, rows = parse(path)
    feats, goals = roles(header, rows)
    X = [[val(r, i, num) for i, num in feats] for r in rows]
    G = []
    for r in rows:
        g = [val(r, i, True) for i, _ in goals]
        G.append(None if any(v is None for v in g) else g)

    hist_idx = []
    flagged = []
    decisions = {}
    WARM = 12
    K = 5
    for n, x in enumerate(X):
        flag = False
        if len(hist_idx) >= WARM:
            hg = [G[j] for j in hist_idx]
            sc = scores(hg, goals)
            ss = sorted(sc)
            thr = ss[int(0.25 * len(ss))]
            # feature ranges
            rng = []
            for c, (i, num) in enumerate(feats):
                if num:
                    vs = [X[j][c] for j in hist_idx if X[j][c] is not None]
                    rng.append((min(vs), max(vs)) if vs else (0, 0))
                else:
                    rng.append(None)
            dists = []
            for h, j in enumerate(hist_idx):
                d = 0.0
                cnt = 0
                for c, (i, num) in enumerate(feats):
                    a, b = x[c], X[j][c]
                    if a is None or b is None:
                        continue
                    cnt += 1
                    if num:
                        lo, hi = rng[c]
                        s = hi - lo
                        diff = abs(a - b) / s if s > 0 else 0.0
                    else:
                        diff = 0.0 if a == b else 1.0
                    d += diff * diff
                d = math.sqrt(d / cnt) if cnt else 1.0
                dists.append((d, sc[h]))
            dists.sort(key=lambda t: t[0])
            nb = dists[:K]
            w = [1.0 / (d + 1e-3) for d, _ in nb]
            pred = sum(wi * s for wi, (_, s) in zip(w, nb)) / sum(w)
            flag = pred <= thr
        if flag:
            flagged.append(n)
        decisions[n] = flag
        if G[n] is not None:
            hist_idx.append(n)
    return rows, flagged, decisions


def main():
    path = sys.argv[1]
    rows, flagged, decisions = run(path)
    print(f"Processed {len(rows)} plans as they arrived; "
          f"flagged {len(flagged)} as likely top-quarter.")
    print("Flagged rows (0-based):", flagged)
    for a in sys.argv[2:]:
        try:
            k = int(a)
            print(f"Row {k}: {'LOOKS LIKE ONE OF THE BEST' if decisions.get(k) else 'not flagged'}")
        except ValueError:
            pass
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
