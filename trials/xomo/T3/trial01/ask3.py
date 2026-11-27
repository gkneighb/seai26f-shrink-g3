import sys, csv, json, random
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def tofloat(v):
    try:
        return float(v)
    except Exception:
        return None


def cliffs_delta(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    gt = 0
    lt = 0
    bs = np.sort(b)
    for x in a:
        gt += np.searchsorted(bs, x, side="left")
        lt += len(bs) - np.searchsorted(bs, x, side="right")
    return (gt - lt) / (len(a) * len(b))


def perm_test(a, b, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    allv = np.concatenate([a, b])
    na = len(a)
    cnt = 0
    for _ in range(n):
        rng.shuffle(allv)
        if abs(allv[:na].mean() - allv[na:].mean()) >= obs:
            cnt += 1
    return (cnt + 1) / (n + 1)


def compare(a, b):
    if len(a) < 2 or len(b) < 2:
        return "SAME", 1.0, 0.0
    d = cliffs_delta(a, b)
    p = perm_test(a, b)
    diff = (p < 0.05) and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def main():
    path = sys.argv[1]
    header, data = load(path)
    idx = {h: i for i, h in enumerate(header)}
    sel = None
    if len(sys.argv) > 2:
        sel = set(int(x) for x in sys.argv[2:])
    rows = [(i, r) for i, r in enumerate(data) if len(r) == len(header)]
    if sel is not None:
        rows = [(i, r) for i, r in rows if i in sel]
    ri = idx["RISKS-"]
    si = idx["SCED"]
    sced = [tofloat(r[si]) for _, r in rows]
    risk = [tofloat(r[ri]) for _, r in rows]
    valid = [(s, k, r) for s, k, (_, r) in zip(sced, risk, rows) if s is not None and k is not None]
    med = float(np.median([v[0] for v in valid]))
    hi = [k for s, k, _ in valid if s > med]
    lo = [k for s, k, _ in valid if s <= med]
    named, p, d = compare(hi, lo)
    print("SCED median:", med)
    print("Relaxed (SCED > median): n=%d, mean risk=%.3f, median=%.3f" % (len(hi), np.mean(hi), np.median(hi)))
    print("Others: n=%d, mean risk=%.3f, median=%.3f" % (len(lo), np.mean(lo), np.median(lo)))
    print("p=%.4f cliff's delta=%.3f" % (p, d))
    if named == "DIFFERENT":
        print("Relaxed-schedule plans carry %s risk." % ("less" if np.mean(hi) < np.mean(lo) else "more"))
    else:
        print("No real difference in risk: the folklore is not supported.")
    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h = []
        t = []
        for _, r in rows:
            k = tofloat(r[ri])
            if k is None:
                continue
            c = r[ci].strip().lower()
            if c.startswith("h"):
                h.append(k)
            elif c.startswith("t"):
                t.append(k)
        coin, p2, d2 = compare(h, t)
        print("Coin check: p=%.4f delta=%.3f -> %s" % (p2, d2, coin))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
