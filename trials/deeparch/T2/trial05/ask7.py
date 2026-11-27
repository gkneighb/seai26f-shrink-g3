import sys
import json
from ask1 import load, to_num

GOAL = "Aws-theano-"


def features(header, rows, gi):
    cols = [j for j in range(len(header))
            if j != gi and not header[j].endswith("X")]
    lo, hi = {}, {}
    for j in cols:
        xs = [to_num(r[j]) for r in rows if j < len(r)]
        xs = [x for x in xs if x is not None]
        lo[j] = min(xs) if xs else 0.0
        hi[j] = max(xs) if xs else 1.0
    feats = []
    for r in rows:
        f = []
        for j in cols:
            x = to_num(r[j]) if j < len(r) else None
            f.append(None if x is None else (x - lo[j]) / ((hi[j] - lo[j]) or 1.0))
        feats.append(f)
    return feats


def dist(a, b):
    d = 0.0
    for x, y in zip(a, b):
        d += 0.25 if x is None or y is None else (x - y) ** 2
    return d ** 0.5


def predict(f, labelled, feats, k=4):
    ds = sorted((dist(f, feats[i]), g) for i, g in labelled.items())[:k]
    w = [1.0 / (d + 1e-3) for d, _ in ds]
    return sum(wi * g for wi, (_, g) in zip(w, ds)) / sum(w)


def run(path, budget=12, picks_n=12):
    header, rows = load(path)
    gi = header.index(GOAL)
    n = len(rows)
    feats = features(header, rows, gi)
    labelled = {}

    def look(i):
        v = to_num(rows[i][gi]) if gi < len(rows[i]) else None
        labelled[i] = v
        return v

    # initial: farthest-point sampling starting near centroid
    ninit = min(6, budget, n)
    dim = len(feats[0]) if feats else 0
    cen = []
    for c in range(dim):
        xs = [f[c] for f in feats if f[c] is not None]
        cen.append(sum(xs) / len(xs) if xs else 0.5)
    chosen = []
    if n:
        chosen.append(min(range(n), key=lambda i: dist(feats[i], cen)))
    while len(chosen) < ninit:
        best = max((i for i in range(n) if i not in chosen),
                   key=lambda i: min(dist(feats[i], feats[c]) for c in chosen))
        chosen.append(best)
    for i in chosen:
        look(i)
    labelled = {i: g for i, g in labelled.items() if g is not None}
    tried = set(chosen)

    while len(tried) < min(budget, n):
        if not labelled:
            i = next(i for i in range(n) if i not in tried)
            tried.add(i)
            v = look(i)
            if v is not None:
                labelled[i] = v
            continue
        gs = list(labelled.values())
        spread = (max(gs) - min(gs)) or 1.0
        best, bs = None, None
        for i in range(n):
            if i in tried:
                continue
            p = predict(feats[i], labelled, feats)
            dn = min(dist(feats[i], feats[j]) for j in tried)
            s = p - 0.7 * spread * dn
            if bs is None or s < bs:
                best, bs = i, s
        tried.add(best)
        v = look(best)
        if v is not None:
            labelled[best] = v

    scored = []
    for i in range(n):
        if i in labelled:
            scored.append((labelled[i], i))
        elif labelled:
            scored.append((predict(feats[i], labelled, feats), i))
    scored.sort()
    picks = [i for _, i in scored[:picks_n]]
    print("Looked at the bills of %d rows: %s" % (len(tried), sorted(tried)))
    print("Recommended runs (best first):")
    for v, i in scored[:picks_n]:
        tag = "known" if i in labelled else "estimated"
        print(" row %d %s bill %.4f" % (i, tag, v))
    return sorted(tried), picks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    lab, picks = run(sys.argv[1])
    print("RESULT " + json.dumps({"labelled": lab, "picks": picks}))


if __name__ == "__main__":
    main()
