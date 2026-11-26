import sys, json
from ezr import Tbl, csv, Num


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    names = tbl.cols.names
    ri = names.index("RISKS-")
    r0 = int(picks[0])
    row = rows[r0]
    lab = [r for i, r in enumerate(rows) if i != r0 and r[ri] != "?"]
    risks = sorted(r[ri] for r in rows if r[ri] != "?")
    thr = risks[int(len(risks) * 0.75)]
    step = max(1, len(lab) // 1500)
    train = lab[::step]
    xs = tbl.cols.x

    def predict(cand):
        near = sorted((tbl.distx(cand, r), k) for k, r in enumerate(train))[:5]
        num = den = 0.0
        for d, k in near:
            w = 1.0 / (d + 1e-3)
            num += w * train[k][ri]
            den += w
        return num / den

    def cands(c):
        vals = sorted(set(r[c.at] for r in rows if r[c.at] != "?"))
        if isinstance(c, Num) and len(vals) > 12:
            vals = sorted(set(vals[int(i * (len(vals) - 1) / 11)] for i in range(12)))
        return vals

    def size(c, a, b):
        if isinstance(c, Num):
            rng = c.norm(a) - c.norm(b) if False else None
            vs = [r[c.at] for r in rows if r[c.at] != "?"]
            rg = (max(vs) - min(vs)) or 1
            return abs(a - b) / rg
        return 1.0

    cur = list(row)
    base = row[ri]
    print("Row %d has RISKS-=%s; riskiest-quarter threshold is %s" % (r0, base, thr))
    changes = {}
    pred = predict(cur)
    for _ in range(5):
        if pred < thr:
            break
        options = []
        for c in xs:
            if c.at in [names.index(k) for k in changes]:
                continue
            if cur[c.at] == "?":
                continue
            for v in cands(c):
                if v == cur[c.at]:
                    continue
                t = list(cur)
                t[c.at] = v
                options.append((predict(t), size(c, v, cur[c.at]), c, v))
        if not options:
            break
        good = [o for o in options if o[0] < thr]
        if good:
            o = min(good, key=lambda o: (o[1], o[0]))
        else:
            o = min(options, key=lambda o: o[0])
        pred = o[0]
        cur[o[2].at] = o[3]
        changes[o[2].name] = o[3]
    if changes:
        print("Smallest change found (predicted RISKS- about %.2f, below %s: %s):"
              % (pred, thr, pred < thr))
        for k, v in changes.items():
            print(" - set %s from %s to %s" % (k, row[names.index(k)], v))
    else:
        print("No change found that lowers predicted risk.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
