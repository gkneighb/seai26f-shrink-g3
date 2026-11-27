import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def setup(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        h = h.strip()
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, h.endswith("+")))
        else:
            feats.append(i)
    return feats, goals


def run(path, only=None):
    header, rows = load(path)
    feats, goals = setup(header)
    fvals = []
    gvals = []
    for r in rows:
        r = r + ["?"] * (len(header) - len(r))
        fvals.append([r[i].strip() if r[i].strip() != "?" else None for i in feats])
        gvals.append([num(r[i]) for i, _ in goals])
    flagged = []
    K, MINH = 7, 8
    for t in range(len(rows)):
        if t >= MINH:
            # goal normalisation from history
            los, his = [], []
            for j in range(len(goals)):
                v = [gvals[s][j] for s in range(t) if gvals[s][j] is not None]
                los.append(min(v) if v else 0)
                his.append(max(v) if v else 1)
            scores = []
            for s in range(t):
                tot = 0
                for j, (_, mx) in enumerate(goals):
                    g = gvals[s][j]
                    if g is None:
                        n = 0.5
                    else:
                        rg = (his[j] - los[j]) or 1
                        n = (g - los[j]) / rg
                        if mx:
                            n = 1 - n
                    tot += n * n
                scores.append(math.sqrt(tot / max(1, len(goals))))
            srt = sorted(scores)
            thr = srt[max(0, int(len(srt) * 0.25) - 1)]
            # feature ranges
            rng = []
            for k in range(len(feats)):
                v = [num(fvals[s][k]) for s in range(t) if num(fvals[s][k]) is not None]
                rng.append((min(v), max(v)) if v else (0, 1))
            dists = []
            for s in range(t):
                d = 0
                c = 0
                for k in range(len(feats)):
                    a, b = fvals[t][k], fvals[s][k]
                    if a is None or b is None:
                        continue
                    x, y = num(a), num(b)
                    if x is not None and y is not None:
                        w = (rng[k][1] - rng[k][0]) or 1
                        diff = (x - y) / w
                    else:
                        diff = 0 if a == b else 1
                    d += diff * diff
                    c += 1
                d = math.sqrt(d / c) if c else 1e9
                dists.append((d, s))
            dists.sort()
            nb = [s for _, s in dists[:K]]
            good = sum(1 for s in nb if scores[s] <= thr)
            if good >= 3:
                flagged.append(t)
    if only is not None:
        flagged = [r for r in flagged if r in only]
    print("Flagged %d of %d plans as likely top-quarter when they arrived:" % (len(flagged), len(rows)))
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    only = None
    if len(sys.argv) > 2:
        try:
            only = set(int(x.strip(",")) for x in sys.argv[2:])
        except Exception:
            only = None
    run(sys.argv[1], only)
