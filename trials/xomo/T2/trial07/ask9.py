import sys
import json
from ask1 import load, goal_indices
from ask2 import tofloat
from ask8 import make


def strange(header, rows, k=5, top=5):
    gi = goal_indices(header)
    vals = {}
    for n, r in enumerate(rows):
        g = [tofloat(r[i]) if i < len(r) else None for i in gi]
        if all(x is not None for x in g):
            vals[n] = g
    if len(vals) < 3:
        return [], {}
    fi, dist, size, pred = make(header, rows, {})
    sd = []
    for j in range(len(gi)):
        v = [g[j] for g in vals.values()]
        m = sum(v) / len(v)
        s = (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5
        sd.append(s or 1.0)
    errs = {}
    ids = list(vals)
    for n in ids:
        ds = sorted((dist(rows[n], rows[m]), m) for m in ids if m != n)[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in ds]
        sw = sum(ws)
        tot = 0.0
        for j in range(len(gi)):
            p = sum(w * vals[m][j] for w, (_, m) in zip(ws, ds)) / sw
            tot += ((p - vals[n][j]) / sd[j]) ** 2
        errs[n] = (tot / len(gi)) ** 0.5
    ranked = sorted(errs, key=lambda n: (-errs[n], n))[:top]
    return ranked, errs


def main():
    header, rows = load(sys.argv[1])
    ranked, errs = strange(header, rows)
    print("Plans whose goals least fit what similar plans (by inputs) achieved, strangest first:")
    gi = goal_indices(header)
    for n in ranked:
        g = ", ".join("%s=%s" % (header[i], rows[n][i]) for i in gi)
        print("row %d: misfit %.3f; %s" % (n, errs[n], g))
    print("RESULT " + json.dumps({"strange": ranked}))


if __name__ == "__main__":
    main()
