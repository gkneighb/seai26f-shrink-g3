import sys
import json
import math

from ask1 import load, to_num
from ask2 import feature_stats, vec

GOAL = "Aws-theano-"


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def run(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]
    known = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        g = to_num(r[gi]) if gi < len(r) else None
        if g is not None:
            known.append((i, g))
    if len(known) < 4:
        print("Not enough data.")
        print('RESULT {"strange": []}')
        return
    idx = [i for i, _ in known]
    stats = feature_stats(rows, feats, idx)
    vs = {i: vec(rows[i], stats) for i in idx}
    ys = dict(known)
    k = 5
    resid = []
    for i in idx:
        ds = sorted((dist(vs[i], vs[j]), ys[j]) for j in idx if j != i)[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in ds]
        p = sum(w * y for w, (_, y) in zip(ws, ds)) / sum(ws)
        resid.append((i, ys[i] - p))
    rs = sorted(r for _, r in resid)
    med = rs[len(rs) // 2]
    devs = sorted(abs(r - med) for r in rs)
    mad = devs[len(devs) // 2] or 1e-9
    scored = sorted(((abs(r - med) / mad, i, r) for i, r in resid), reverse=True)
    top = scored[:5]
    print("Runs whose bill doesn't fit their settings (compared with similar configs):")
    for s, i, r in top:
        print(f"  row {i}: bill={ys[i]:.4g}, off from similar-config estimate by {r:+.4g} (score {s:.1f})")
    print("RESULT " + json.dumps({"strange": [i for _, i, _ in top]}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.split(","):
                p = p.strip()
                if p.isdigit():
                    subset.add(int(p))
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
