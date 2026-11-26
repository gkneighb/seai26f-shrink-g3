import sys, csv, json, math


def num(v):
    v = v.strip()
    if v.lower() in ("true", "yes"):
        return 1.0
    if v.lower() in ("false", "no"):
        return 0.0
    try:
        return float(v)
    except ValueError:
        return 0.0


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def run(path):
    header, rows = load(path)
    gi = [i for i, h in enumerate(header) if h.endswith("+")]
    fi = [i for i, h in enumerate(header)
          if i not in gi and not h.endswith("X") and h[:1].isupper()]
    X = [[num(r[i]) if i < len(r) else 0.0 for i in fi] for r in rows]
    Y = [sum(num(r[i]) for i in gi if i < len(r)) for r in rows]
    d = len(fi)
    lo = [math.inf] * d
    hi = [-math.inf] * d
    preds = []
    flagged = []
    K = 7
    for n in range(len(rows)):
        x = X[n]
        p = 0.0
        if n >= 8:
            rng = [(hi[j] - lo[j]) or 1.0 for j in range(d)]
            ds = []
            for m in range(n):
                s = 0.0
                xm = X[m]
                for j in range(d):
                    t = (x[j] - xm[j]) / rng[j]
                    s += t * t
                ds.append((s, m))
            ds.sort()
            nb = ds[:K]
            wsum = 0.0
            tot = 0.0
            for s, m in nb:
                w = 1.0 / (math.sqrt(s) + 0.05)
                wsum += w
                tot += w * Y[m]
            p = tot / wsum
            sp = sorted(preds[8:]) if len(preds) > 8 else []
            if sp:
                thr = sp[int(0.75 * (len(sp) - 1))]
                if p >= thr and p > 0 and len(flagged) <= 0.25 * (n + 1) + 1:
                    flagged.append(n)
            elif p > 0:
                flagged.append(n)
        preds.append(p)
        for j in range(d):
            if x[j] < lo[j]:
                lo[j] = x[j]
            if x[j] > hi[j]:
                hi[j] = x[j]
    hits = sum(1 for i in flagged if Y[i] > 0)
    print(f"Rows: {len(rows)}; flagged {len(flagged)} as they arrived; "
          f"{hits} of them actually had a smell.")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
