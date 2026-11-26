import sys, json
from ezr import Tbl, csv


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def predict(train, target, xs, gi, k=5):
    spans = []
    for c in xs:
        vals = [r[c] for r in train if isnum(r[c])]
        spans.append((min(vals), (max(vals) - min(vals)) or 1) if vals else (0, 1))
    scored = []
    for r in train:
        d = 0.0
        for c, (lo, sp) in zip(xs, spans):
            a, b = r[c], target[c]
            if isnum(a) and isnum(b):
                d += ((a - b) / sp) ** 2
            else:
                d += 0 if a == b else 1
        scored.append((d ** 0.5, r[gi]))
    scored.sort(key=lambda p: p[0])
    near = scored[:k]
    w = [1.0 / (d + 1e-3) for d, _ in near]
    return sum(wi * y for wi, (_, y) in zip(w, near)) / sum(w)


def main(path, picks=None):
    t = Tbl(csv(path))
    gi = t.cols.y[0].at
    xs = [c.at for c in t.cols.x]
    rows = t.rows
    seen = []
    flagged = []
    warm = 10
    for i, r in enumerate(rows):
        if len(seen) >= warm:
            ys = sorted(s[gi] for s in seen)
            thr = ys[int(0.3 * (len(ys) - 1))]
            p = predict(seen, r, xs, gi)
            if p <= thr:
                flagged.append(i)
        if isnum(r[gi]):
            seen.append(r)
    print("Flagged %d of %d arriving configs as likely cheap (best quarter):" % (len(flagged), len(rows)))
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
