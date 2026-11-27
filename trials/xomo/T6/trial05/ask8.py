import sys, json
from ezr import Tbl, Num
from ask6 import build, isnum


def predict(t, row, train, risks, k=7):
    ds = sorted((t.distx(row, r), j) for j, r in enumerate(train))[:k]
    ws = [1.0 / (d + 1e-3) for d, _ in ds]
    return sum(w * risks[j] for w, (d, j) in zip(ws, ds)) / sum(ws)


def cand_values(c, rows):
    vals = sorted(set(r[c.at] for r in rows if r[c.at] != "?"
                      and (isnum(r[c.at]) or not isinstance(c, Num))),
                  key=lambda v: (str(type(v)), v))
    if len(vals) > 14:
        vals = sorted(set(vals[int(i * (len(vals) - 1) / 13)] for i in range(14)))
    return vals


def main(path, extra):
    idx = int(extra[0])
    t = build(path)
    ry = [y for y in t.cols.y if y.name == "RISKS-"][0]
    rows = t.rows
    row = rows[idx]
    lab = [i for i, r in enumerate(rows) if isnum(r[ry.at])]
    rs = sorted(rows[i][ry.at] for i in lab)
    thr = rs[int(len(rs) * 0.75)]
    cur = row[ry.at]
    print("Riskiest-quarter cut-off: RISKS- >= %s; this plan: %s" % (thr, cur))
    if not isnum(cur) or cur < thr:
        print("This plan is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    pool = [i for i in lab if i != idx]
    step = max(1, len(pool) // 400)
    pool = pool[::step]
    train = [rows[i] for i in pool]
    risks = [rows[i][ry.at] for i in pool]

    base = predict(t, row, train, risks)
    print("Model-estimated risk of current plan: %.3f" % base)
    target = min(thr, base) if False else thr

    singles = []
    for c in t.cols.x:
        for v in cand_values(c, rows):
            if v == row[c.at]:
                continue
            nr = list(row)
            nr[c.at] = v
            p = predict(t, nr, train, risks)
            singles.append((p, c.dist(row[c.at], v), c, v))
    ok = [s for s in singles if s[0] < thr]
    best = None
    if ok:
        s = min(ok, key=lambda z: (z[1], z[0]))
        best = [(s[2], s[3])]
    else:
        top, seen = [], set()
        for s in sorted(singles, key=lambda z: z[0]):
            if s[2].at in seen:
                continue
            seen.add(s[2].at)
            top.append(s)
            if len(top) >= 12:
                break
        pairs = []
        for i, a in enumerate(top):
            for b in top[i + 1:]:
                nr = list(row)
                nr[a[2].at] = a[3]
                nr[b[2].at] = b[3]
                p = predict(t, nr, train, risks)
                pairs.append((p, a[1] + b[1], a, b))
        okp = [z for z in pairs if z[0] < thr]
        if okp:
            z = min(okp, key=lambda z: (z[1], z[0]))
            best = [(z[2][2], z[2][3]), (z[3][2], z[3][3])]
        else:
            nr = list(row)
            chosen = []
            for _ in range(6):
                opts = []
                for c in t.cols.x:
                    if any(c is x for x, _ in chosen):
                        continue
                    for v in cand_values(c, rows):
                        if v == nr[c.at]:
                            continue
                        q = list(nr)
                        q[c.at] = v
                        opts.append((predict(t, q, train, risks), c, v))
                if not opts:
                    break
                p, c, v = min(opts, key=lambda z: z[0])
                nr[c.at] = v
                chosen.append((c, v))
                if p < thr:
                    break
            best = chosen
    changes = {}
    for c, v in best or []:
        changes[c.name] = v
        print("  change %s: %s -> %s" % (c.name, row[c.at], v))
    nr = list(row)
    for c, v in best or []:
        nr[c.at] = v
    print("Model-estimated risk after change: %.3f" % predict(t, nr, train, risks))
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
