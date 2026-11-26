import sys
import json
import math

from ask1 import load, goal_columns
from ask2 import feature_columns, parse_features, distance, cell
from ask3 import num
from ask5 import candidates
from itertools import combinations

K = 5


def knn_risk(p, known, parsed, ptr, feats, lo, hi, skip):
    nb = sorted((distance(p, parsed[m], feats, lo, hi), m)
                for m in known if m != skip)[:K]
    ws = [1.0 / (d + 0.01) for d, _ in nb]
    return sum(w * ptr[m] for w, (_, m) in zip(ws, nb)) / sum(ws)


def clean(v):
    if isinstance(v, float) and v == int(v):
        return int(v)
    return v


def analyse(header, rows, n):
    goals = goal_columns(header)
    feats = feature_columns(header, goals)
    parsed = parse_features(rows, feats)
    ri = header.index("RISKS-")
    risk = [num(r, ri) for r in rows]
    known = [m for m in range(len(rows)) if risk[m] is not None]
    ptr = {m: risk[m] for m in known}
    srt = sorted((risk[m] for m in known), reverse=True)
    nq = max(1, int(math.ceil(len(srt) / 4.0)))
    thr = srt[nq - 1]
    cur = risk[n]
    info = {"thr": thr, "cur": cur, "nq": nq}
    if cur is not None and cur < thr:
        return info, {}
    lo, hi = [], []
    for j, (_, numeric) in enumerate(feats):
        if numeric:
            v = [p[j] for p in parsed if p[j] is not None]
            lo.append(min(v) if v else 0.0)
            hi.append(max(v) if v else 0.0)
        else:
            lo.append(0.0)
            hi.append(0.0)
    base = parsed[n]
    info["base_pred"] = knn_risk(base, known, parsed, ptr, feats, lo, hi, n)

    def cost(j, v):
        if base[j] == v:
            return 0.0
        if feats[j][1]:
            span = hi[j] - lo[j]
            if base[j] is None:
                return 1.0
            return abs(v - base[j]) / span if span else 0.0
        return 1.0

    opts = {}
    for j, (ci, numeric) in enumerate(feats):
        vals = [p[j] for p in parsed if p[j] is not None]
        if not vals:
            continue
        c = candidates(vals) if numeric else sorted(set(vals))
        opts[j] = [v for v in c if v != base[j]]

    def pred(change):
        p = list(base)
        for j, v in change.items():
            p[j] = v
        return knn_risk(p, known, parsed, ptr, feats, lo, hi, n)

    singles = []
    for j, vs in opts.items():
        for v in vs:
            r = pred({j: v})
            singles.append((r, j, v))
    ok = [(cost(j, v), r, {j: v}) for r, j, v in singles if r < thr]
    best = None
    if ok:
        best = min(ok, key=lambda t: (t[0], t[1]))
    else:
        colbest = {}
        for r, j, v in singles:
            if j not in colbest or r < colbest[j][0]:
                colbest[j] = (r, j, v)
        top = sorted(colbest.values())[:8]
        topcols = [j for _, j, _ in top]
        cands = []
        for a, b in combinations(topcols, 2):
            for va in opts[a]:
                for vb in opts[b]:
                    r = pred({a: va, b: vb})
                    if r < thr:
                        cands.append((cost(a, va) + cost(b, vb), r,
                                      {a: va, b: vb}))
        if cands:
            best = min(cands, key=lambda t: (t[0], t[1]))
        else:
            ch = {}
            r = info["base_pred"]
            for _ in range(6):
                step = None
                for j in topcols:
                    if j in ch:
                        continue
                    for v in opts[j]:
                        t = dict(ch)
                        t[j] = v
                        rr = pred(t)
                        if step is None or rr < step[0]:
                            step = (rr, j, v)
                if step is None:
                    break
                ch[step[1]] = step[2]
                r = step[0]
                if r < thr:
                    break
            best = (sum(cost(j, v) for j, v in ch.items()), r, ch)
    c, r, ch = best
    info["new_pred"] = r
    out = {header[feats[j][0]]: clean(v) for j, v in ch.items()}
    info["old"] = {header[feats[j][0]]: cell(rows[n], feats[j][0]) for j in ch}
    return info, out


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row number>")
        return
    header, rows = load(sys.argv[1])
    n = int(sys.argv[2])
    info, changes = analyse(header, rows, n)
    print(f"Riskiest quarter = the {info['nq']} plans with RISKS- >= "
          f"{info['thr']}. Row {n} has RISKS- = {info['cur']}.")
    if not changes:
        print("This plan is not in the riskiest quarter; no change needed.")
    else:
        print("Smallest change found (fewest settings, then smallest "
              "normalised move), judged by the 5 most similar other plans:")
        for k, v in changes.items():
            print(f"  {k}: {info['old'][k]} -> {v}")
        print(f"Predicted RISKS- before {info['base_pred']:.3f}, after "
              f"{info['new_pred']:.3f} (threshold {info['thr']}).")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
