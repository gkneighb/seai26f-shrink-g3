import sys, json
from ezr import Num
from ask6 import build, isnum


def main(path):
    t = build(path)
    rows = t.rows
    xs = t.cols.x
    ys = t.cols.y
    vec = []
    for r in rows:
        v = []
        for c in xs:
            x = r[c.at]
            if x == "?":
                v.append(None)
            elif isinstance(c, Num):
                v.append(c.norm(x) if isnum(x) else None)
            else:
                v.append(x)
        vec.append(v)
    ynorm = []
    for r in rows:
        ynorm.append([y.norm(r[y.at]) if isnum(r[y.at]) else None for y in ys])
    isnumcol = [isinstance(c, Num) for c in xs]
    lab = [i for i in range(len(rows)) if any(v is not None for v in ynorm[i])]
    step = max(1, len(lab) // 300)
    pool = lab[::step]
    k = 7

    def dist(a, b):
        d = 0.0
        for j in range(len(a)):
            p, q = a[j], b[j]
            if p is None or q is None:
                g = 1.0 if (p is None and q is None) else 0.5
            elif isnumcol[j]:
                g = abs(p - q)
            else:
                g = 0.0 if p == q else 1.0
            d += g * g
        return d

    scores = []
    for i in range(len(rows)):
        if i not in lab_set if False else False:
            pass
        if all(v is None for v in ynorm[i]):
            scores.append((0.0, i))
            continue
        ds = sorted((dist(vec[i], vec[j]), j) for j in pool if j != i)[:k]
        if not ds:
            scores.append((0.0, i))
            continue
        errs = []
        for g in range(len(ys)):
            yv = ynorm[i][g]
            if yv is None:
                continue
            num = den = 0.0
            for d, j in ds:
                yj = ynorm[j][g]
                if yj is None:
                    continue
                w = 1.0 / (d ** 0.5 + 1e-3)
                num += w * yj
                den += w
            if den:
                errs.append((yv - num / den) ** 2)
        s = (sum(errs) / len(errs)) ** 0.5 if errs else 0.0
        scores.append((s, i))
    scores.sort(key=lambda z: (-z[0], z[1]))
    top = [i for _, i in scores[:5]]
    print("Rows whose goal numbers least fit what similar plans show (strangest first):")
    for s, i in scores[:5]:
        print("  row %d: misfit %.4f, goals %s" % (
            i, s, [rows[i][y.at] for y in ys]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1])
