import sys
import json

from ask1 import load, to_num
from ask2 import prep


def best_for_column(vals, smelly):
    """vals: list of (x, label). Return (score, spec) for best condition."""
    pts = [(x, s) for x, s in zip(vals, smelly) if x is not None]
    P = sum(1 for _, s in pts if s)
    N = len(pts) - P
    if P == 0 or N == 0:
        return None
    distinct = sorted(set(x for x, _ in pts))
    if len(distinct) < 2:
        return None

    def score(pred):
        tp = sum(1 for x, s in pts if s and pred(x))
        fp = sum(1 for x, s in pts if not s and pred(x))
        return tp / P - fp / N, tp, fp

    best = None
    if len(distinct) <= 2:
        for v in distinct:
            sc, tp, fp = score(lambda x, v=v: x == v)
            if best is None or sc > best[0]:
                best = (sc, {"value": v}, tp, fp)
    else:
        if len(distinct) > 60:
            cands = [distinct[int(i * (len(distinct) - 1) / 59)] for i in range(60)]
        else:
            cands = distinct
        lo_all, hi_all = distinct[0], distinct[-1]
        for c in cands:
            sc, tp, fp = score(lambda x, c=c: x >= c)
            if best is None or sc > best[0]:
                best = (sc, {"lo": c, "hi": hi_all}, tp, fp)
            sc, tp, fp = score(lambda x, c=c: x <= c)
            if sc > best[0]:
                best = (sc, {"lo": lo_all, "hi": c}, tp, fp)
    return best + (P, N)


def explain(header, rows):
    goals, feats = prep(header, rows)
    smelly = []
    for r in rows:
        s = 0.0
        for g in goals:
            v = to_num(r[g]) if g < len(r) else None
            if v is not None:
                s += v
        smelly.append(s > 0)
    results = []
    for i in feats:
        col = [to_num(r[i]) if i < len(r) else None for r in rows]
        b = best_for_column(col, smelly)
        if b is None or b[0] <= 0:
            continue
        results.append((b[0], header[i], b))
    results.sort(key=lambda t: -t[0])
    return results[:6], sum(smelly), len(rows)


def fmt(x):
    return ("%d" % x) if float(x) == int(x) else ("%.4g" % x)


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    top, ns, n = explain(header, rows)
    print("%d of %d methods are smelly (Is_LM+ or Is_FE+)." % (ns, n))
    print("Metrics that best separate smelly from clean methods:")
    factors = []
    for sc, name, b in top:
        spec = b[1]
        tp, fp, P, N = b[2], b[3], b[4], b[5]
        d = {"column": name}
        d.update({k: (int(v) if float(v) == int(v) else v) for k, v in spec.items()})
        factors.append(d)
        if "value" in spec:
            cond = "%s = %s" % (name, fmt(spec["value"]))
        else:
            cond = "%s in [%s, %s]" % (name, fmt(spec["lo"]), fmt(spec["hi"]))
        print("- %s: covers %.0f%% of smelly vs %.0f%% of clean methods (separation %.2f)"
              % (cond, 100.0 * tp / P, 100.0 * fp / N, sc))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
