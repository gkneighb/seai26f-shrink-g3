import sys
import json
import math

from ask1 import load, to_num
from ask2 import build_features


def tf(x):
    return math.copysign(math.log1p(abs(x)), x)


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        return
    header, rows = load(sys.argv[1])
    t = int(sys.argv[2])
    idx = {h: i for i, h in enumerate(header)}
    goals, X = build_features(header, rows)
    goals = [g for g in goals if g.endswith("+")]
    feats = [h for h in header if h[:1].isupper() and not h.endswith("+")
             and not h.endswith("-") and not h.endswith("X")]
    nf = len(feats)

    def lab(r, g):
        return to_num(r[idx[g]]) if idx[g] < len(r) else None

    cur = [lab(rows[t], g) for g in goals]
    if all((v or 0) < 0.5 for v in cur):
        print("Row is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    trains = {}
    for g in goals:
        trains[g] = [i for i in range(len(rows)) if i != t and lab(rows[i], g) is not None]

    # column scaling
    raw_cols = []
    lo = []
    span = []
    for f in feats:
        vals = []
        for r in rows:
            v = to_num(r[idx[f]]) if idx[f] < len(r) else None
            if v is not None and v == v and not math.isinf(v):
                vals.append(v)
        raw_cols.append(vals)
        tv = [tf(v) for v in vals] or [0.0]
        lo.append(min(tv))
        span.append((max(tv) - min(tv)) or 1.0)

    def scale(j, v):
        return (tf(v) - lo[j]) / span[j]

    allt = sorted(set(i for g in goals for i in trains[g]))
    xt = X[t]

    def score(vec_d):
        # vec_d: dict train idx -> squared dist; returns (sum p, all unflagged)
        tot = 0.0
        ok = True
        for g in goals:
            ds = sorted((vec_d[i], i) for i in trains[g])[:7]
            w1 = w0 = 0.0
            for d, i in ds:
                w = 1.0 / (math.sqrt(max(d, 0)) + 1e-6)
                if lab(rows[i], g) >= 0.5:
                    w1 += w
                else:
                    w0 += w
            if w1 + w0 > 0:
                tot += w1 / (w1 + w0)
            if w1 > w0:
                ok = False
        return tot, ok

    cur_vec = list(xt)
    dist = {i: sum((a - b) ** 2 for a, b in zip(cur_vec, X[i])) for i in allt}

    def cands(j):
        vals = sorted(set(raw_cols[j]))
        if len(vals) > 40:
            vals = [vals[int(k * (len(vals) - 1) / 39)] for k in range(40)]
        return vals

    def try_change(j, v, vec, dd):
        nv = scale(j, v)
        nd = {i: dd[i] - (vec[j] - X[i][j]) ** 2 + (nv - X[i][j]) ** 2 for i in allt}
        return nv, nd

    orig_raw = {f: to_num(rows[t][idx[f]]) for f in feats}
    changes = {}
    # single-change search
    best = None
    for j, f in enumerate(feats):
        for v in cands(j):
            if orig_raw[f] is not None and v == orig_raw[f]:
                continue
            nv, nd = try_change(j, v, cur_vec, dist)
            s, ok = score(nd)
            if ok:
                cost = abs(nv - cur_vec[j])
                if best is None or cost < best[0]:
                    best = (cost, f, v)
    if best:
        changes[best[1]] = best[2]
    else:
        vec = list(cur_vec)
        dd = dict(dist)
        s0, _ = score(dd)
        for _ in range(6):
            bb = None
            for j, f in enumerate(feats):
                for v in cands(j):
                    nv, nd = try_change(j, v, vec, dd)
                    s, ok = score(nd)
                    key = (not ok, s, abs(nv - vec[j]))
                    if bb is None or key < bb[0]:
                        bb = (key, j, f, v, nv, nd)
            _, j, f, v, nv, nd = bb
            vec[j] = nv
            dd = nd
            changes[f] = v
            if not bb[0][0]:
                break

    def fmt(x):
        return int(x) if float(x).is_integer() else round(x, 4)

    changes = {k: fmt(v) for k, v in changes.items()}
    print("Smallest suggested change to un-flag this method (Is_LM+ and Is_FE+ both predicted 0):")
    for k, v in changes.items():
        print(f"  {k}: {fmt(orig_raw[k]) if orig_raw[k] is not None else '?'} -> {v}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
